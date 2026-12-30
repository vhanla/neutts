// neuttscpp: FORK de neutts/runtime/src/runtime/src/backend.cpp (neurun::Compute),
// fase 3: multi-backend con ggml_backend_sched SIN tocar neutts/.
// Solo Linux x86_64.
//
// Modo CUDA (g_device_mode==1): scheduler [cuda, cpu] con op_offload=true.
//   - Ops soportadas por CUDA (p.ej. GGML_OP_MUL_MAT Q8_0 -> DP4A en TU116):
//     GTX 1650 sm_75. - Ops custom de ggml (kv_store_op, overlap_add_op, rope/gelu/
//     snake en ops.cpp) NO las soporta CUDA: el scheduler las segmenta a la CPU
//     Haswell en vez de abortar el grafo. Puede haber muchos segmentos PCIe en
//     grafos backbone pequenos; el bench --device cpu|cuda lo mide.
//   - Split backbone GPU / decoder CPU: minidec NO tiene Compute propio (recibe
//     el del Generator, ver neutts_mini.cpp decode_chunk/work), asi que el split
//     por instancia es imposible sin forkear neutts_mini. En su lugar se clasifica
//     por la etiqueta del grafo (neurun::label_graph -> ultimo nodo "prof:<tag>"):
//       "prof:mdec.*"  (latent_in, transformer, seanet del decoder)
//           -> alloc+compute 100% CPU (sin transferencias de audio por PCIe)
//       resto ("prof:mtts.*", "prof:venc.*", sin etiqueta)
//           -> ggml_backend_sched (CUDA preferente, fallback CPU por op)
//   - backend_ = instancia CPU: ggml_backend_get_default_buffer_type() da CPU,
//     asi los buffers persistentes (alloc_ctx_tensors en minidec/minitts) y el
//     galloc_ quedan en RAM; el scheduler copia a GPU por segmentos.
//   - Fix is_alloc: el scheduler solo admite UN grafo asignado a la vez
//     (GGML_ASSERT(!sched->is_alloc)), pero minitts asigna varios KeptGraph
//     persistentes (Branch::append) antes de ejecutarlos y reutiliza grafos
//     pre-asignados. Se lleva tracking (SchedEntry::alloc_gf): antes de asignar
//     un grafo DISTINTO se hace ggml_backend_sched_reset(); en run(), si el grafo
//     activo no es el asignado, se re-asigna antes de sched_graph_compute().
//     Los inputs que minitts hace con ggml_backend_tensor_set entre alloc y run
//     quedan intactos cuando el grafo ya es el asignado (no se re-asigna).
// El header fusionado de ggml NO declara sched (overlay sin esas decls): se
// declaran extern "C" aqui con las firmas upstream (ggml-backend.h).
// Enlazado: OBJECT delante de libneutts_engine.a (ver CMakeLists.txt).
#include "neurun/backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <execinfo.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <cstdio>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

extern "C" ggml_backend_reg_t ggml_backend_cuda_reg(); // ggml-cuda.h (build externo)

extern "C" {
ggml_backend_sched_t ggml_backend_sched_new(ggml_backend_t * backends,
                                            ggml_backend_buffer_type_t * bufts,
                                            int n_backends, size_t graph_size,
                                            bool parallel, bool op_offload);
void ggml_backend_sched_free(ggml_backend_sched_t sched);
void ggml_backend_sched_reset(ggml_backend_sched_t sched);
bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched,
                                                  struct ggml_cgraph * graph);
int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched);
bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op);
}

namespace {
std::atomic<int> g_device_mode{0}; // 0 = CPU, 1 = CUDA(sched)+CPU

bool want_cuda() { return g_device_mode.load(std::memory_order_acquire) == 1; }

ggml_backend_dev_t cuda_device() {
    static ggml_backend_dev_t dev = []() -> ggml_backend_dev_t {
        ggml_backend_reg_t reg = ggml_backend_cuda_reg();
        if (!reg) return nullptr;
        const size_t n = ggml_backend_reg_dev_count(reg);
        for (size_t i = 0; i < n; ++i) {
            ggml_backend_dev_t d = ggml_backend_reg_dev_get(reg, i);
            if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) return d;
        }
        return nullptr;
    }();
    return dev;
}

int usable_cpus() {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0 && CPU_COUNT(&set) > 0)
        return CPU_COUNT(&set);
    return static_cast<int>(std::thread::hardware_concurrency());
}

// Entrada del scheduler, indexada por el backend CPU (= Compute::backend_).
struct SchedEntry {
    ggml_backend_sched_t sched = nullptr;
    ggml_backend_t cuda = nullptr;
    ggml_backend_t cpu = nullptr; // backend CPU (clave del mapa): para recrear el scheduler
    ggml_threadpool_t cpu_tp = nullptr;
    ggml_cgraph * alloc_gf = nullptr; // grafo asignado ahora mismo en el scheduler
    uint64_t alloc_fp = 0;            // huella del grafo al asignar (nodos/leafs/dims): gf puede mutar entre ensures
    bool reserved = false;               // sched_reserve ya aplicado una vez
    std::recursive_mutex exec_mu;        // serializa ensure+set+run entre hilos (gen/work)
};
std::unordered_map<ggml_backend_t, SchedEntry> g_sched;
std::mutex g_sched_mu; // gen (synth) y side (hilo work) comparten el mapa desde 2 hilos
SchedEntry * sched_find(ggml_backend_t b) {
    std::lock_guard<std::mutex> lk(g_sched_mu);
    auto it = g_sched.find(b);
    return it == g_sched.end() ? nullptr : &it->second; // nodos estables: puntero valido
}
void sched_insert(ggml_backend_t b, ggml_backend_sched_t sched, ggml_backend_t cuda,
                  ggml_threadpool_t tp) {
    std::lock_guard<std::mutex> lk(g_sched_mu);
    auto [it, inserted] = g_sched.try_emplace(b);
    (void)inserted;
    it->second.sched = sched;
    it->second.cuda = cuda;
    it->second.cpu = b;
    it->second.cpu_tp = tp;
    it->second.alloc_gf = nullptr;
    it->second.alloc_fp = 0;
    it->second.reserved = false;
}
void sched_erase(ggml_backend_t b) {
    std::lock_guard<std::mutex> lk(g_sched_mu);
    g_sched.erase(b);
}
std::unordered_map<ggml_cgraph *, SchedEntry *> g_kept_owner; // gf de KeptGraph -> su scheduler propio
SchedEntry * kept_owner_find(ggml_cgraph * gf) {
    if (!gf) return nullptr;
    std::lock_guard<std::mutex> lk(g_sched_mu);
    auto it = g_kept_owner.find(gf);
    return it == g_kept_owner.end() ? nullptr : it->second;
}
thread_local SchedEntry * tl_entry = nullptr; // puesto por KeptGraph::begin, leido en end()

const char * graph_label(struct ggml_cgraph * gf) {
    if (!gf || ggml_graph_n_nodes(gf) <= 0) return "(sin etiqueta)";
    ggml_tensor * last = ggml_graph_node(gf, -1);
    return (last && last->name[0]) ? last->name : "(sin etiqueta)";
}

// CPU pura solo para la etapa acustica final del decoder (latent + seanet).
// mdec.tf / mdec.tf.calls (transformer con MUL_MAT densos) van al scheduler hibrido.
bool tf_cpu_forced() { static const bool v = [] { const char * e = std::getenv("NEUTTS_TF_CPU"); return e && e[0] == '1'; }(); return v; }
bool is_cpu_only_graph(struct ggml_cgraph * gf) {
    static const bool sched_off = [] { const char * e = std::getenv("NEUTTS_SCHED_OFF"); return e && e[0] == '1'; }();
    if (sched_off) return true; // experimento: todo por backend CPU directo, sin scheduler hibrido
    const char * name = graph_label(gf);
    if (std::strncmp(name, "prof:mdec.", 10) != 0) return false;
    return tf_cpu_forced() || std::strncmp(name, "prof:mdec.tf", 12) != 0; // NEUTTS_TF_CPU=1: A/B
}

// --- Profiling opcional (NEUTTS_CUDA_PROFILE=1): cero overhead si esta off ---
struct GraphStat {
    long calls = 0;
    double total_ms = 0.0;
    long splits_total = 0;
    long splits_last = 0;
    long cuda_nodes = 0;
    long cpu_nodes = 0;
};
bool g_prof_on = [] { const char * e = std::getenv("NEUTTS_CUDA_PROFILE"); return e && e[0] == '1'; }();
bool g_prof_printed = false;
std::unordered_map<std::string, GraphStat> g_prof;
std::mutex g_prof_mu;
using ProfClock = std::chrono::steady_clock;
ProfClock::time_point prof_now() { return g_prof_on ? ProfClock::now() : ProfClock::time_point{}; }
void prof_record(struct ggml_cgraph * gf, const SchedEntry * entry, bool hybrid, ProfClock::time_point t0) {
    if (!g_prof_on) return;
    const double ms = std::chrono::duration<double, std::milli>(ProfClock::now() - t0).count();
    std::lock_guard<std::mutex> lk(g_prof_mu);
    GraphStat & st = g_prof[graph_label(gf)];
    st.calls += 1;
    st.total_ms += ms;
    const int n = ggml_graph_n_nodes(gf);
    if (hybrid && entry) {
        const int splits = ggml_backend_sched_get_n_splits(entry->sched);
        st.splits_last = splits;
        st.splits_total += splits;
        for (int i = 0; i < n; ++i) {
            if (ggml_backend_supports_op(entry->cuda, ggml_graph_node(gf, i))) st.cuda_nodes += 1;
            else st.cpu_nodes += 1;
        }
    } else {
        st.cpu_nodes += n;
    }
}
void prof_print() {
    std::vector<std::string> keys;
    for (auto & kv : g_prof) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    for (const std::string & k : keys) {
        const GraphStat & st = g_prof[k];
        std::fprintf(stderr,
                     "[prof] %s calls=%ld total=%.2fms avg=%.3fms splits_last=%ld splits_total=%ld cuda_nodes=%ld cpu_nodes=%ld\n",
                     k.c_str(), st.calls, st.total_ms, st.calls ? st.total_ms / st.calls : 0.0,
                     st.splits_last, st.splits_total, st.cuda_nodes, st.cpu_nodes);
    }
    std::fflush(stderr);
}

// Asigna gf en el scheduler si no es el asignado. Nunca dos sched_alloc_graph
// seguidos sin reset (assert !sched->is_alloc). Si gf ya es el asignado, los
// ggml_backend_tensor_set previos de minitts siguen siendo validos.
void sched_recreate(SchedEntry & e) {
    // El reset de ggml conserva caches de splits/copias indexadas por punteros
    // de tensor ya liberados: al alternar voces (formas distintas, direcciones
    // recicladas) esas entradas quedan obsoletas y el scheduler escribe en
    // buffers equivocados -> corrupcion de heap en host. Recrear el scheduler
    // entero al cambiar la huella del grafo lo evita por construccion.
    ggml_backend_t backs[2] = {e.cuda, e.cpu};
    ggml_backend_sched_t ns = ggml_backend_sched_new(backs, nullptr, 2, 32768, false, true);
    if (!ns) throw std::runtime_error("ggml: can't recreate backend scheduler");
    ggml_backend_sched_free(e.sched);
    e.sched = ns;
    e.alloc_gf = nullptr;
    e.alloc_fp = 0;
    e.reserved = false;
}
void sched_ensure_alloc(SchedEntry & e, ggml_cgraph * gf) {
    std::lock_guard<std::recursive_mutex> lk(e.exec_mu);
    // OJO fase 7: ggml_backend_sched_reserve CORROMPE la numerica en este motor
    // (corr vs CPU 0.01: reutiliza buffers con contenido residual donde el grafo
    // asume memoria limpia). Desactivado por defecto; NEUTTS_USE_RESERVE=1 solo
    // para experimentar. La guarda alloc_gf ya evita reallocs del mismo grafo.
    static const bool use_reserve = [] { const char * e2 = std::getenv("NEUTTS_USE_RESERVE"); return e2 && e2[0] == '1'; }();
    if (!e.reserved && use_reserve) { // reserva buffers del scheduler una vez (evita reallocs por token)
        ggml_backend_sched_reserve(e.sched, gf);
        e.reserved = true;
    }
    static const bool dbg_alloc = [] { const char * e3 = std::getenv("NEUTTS_DEBUG_ALLOC"); return e3 && e3[0] == '1'; }();
    if (dbg_alloc) {
        const int nn = gf ? ggml_graph_n_nodes(gf) : -1;
        std::fprintf(stderr, "[ensure] gf=%p n=%d label=%s alloc_gf=%p\n", (void *)gf, nn,
                     graph_label(gf), (void *)e.alloc_gf);
        if (gf && (nn < 0 || nn > 200000)) { // grafo colgante: volcar llamante y abortar claro
            void * bt[16];
            const int nb = backtrace(bt, 16);
            backtrace_symbols_fd(bt, nb, STDERR_FILENO);
            std::fflush(stderr);
        }
    }
    const int nn_gf = gf ? ggml_graph_n_nodes(gf) : -1;
    uint64_t fp = 0;
    if (gf && nn_gf >= 0 && nn_gf <= 200000) {
        // Huella del grafo: mismo puntero NO basta (el grafo muta al hacer
        // append y, al alternar voces, cambian las dims de los tensores).
        fp = 1469598103934665603ull;
        auto mix = [&](uint64_t v) { fp ^= v; fp *= 1099511628211ull; };
        mix((uint64_t) nn_gf);
        for (int i = 0; i < nn_gf; ++i) {
            ggml_tensor * t = ggml_graph_node(gf, i);
            if (!t) continue;
            mix((uint64_t) ggml_nelements(t)); mix((uint64_t) t->ne[0]); mix((uint64_t) t->ne[1]);
            // Las hojas (inputs/KV) cuelgan de los src: sus dims cambian con la
            // voz (warm 254 vs 270) aunque nodos y conteos coincidan; sin
            // hashearlas, un reuso de asignacion servia buffers cortos.
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                ggml_tensor * src = t->src[j];
                if (src) { mix((uint64_t) ggml_nelements(src)); mix((uint64_t) src->ne[0]); mix((uint64_t) src->ne[1]); }
            }
        }
    }
    if (gf && e.alloc_gf == gf && fp && e.alloc_fp == fp) return; // mismo grafo y mismas formas: reutilizar asignacion
    if (!gf || nn_gf < 0 || nn_gf > 200000)
        throw std::runtime_error("neuttscpp: grafo colgante/corrupto en sched_ensure_alloc (n=" +
                                 std::to_string(nn_gf) + ")");
    if (dbg_alloc) std::fprintf(stderr, "[alloc] reset+alloc %s (antes: %s)\n", graph_label(gf), e.alloc_gf ? graph_label(e.alloc_gf) : "-");
    static const bool recreate = [] { const char * e2 = std::getenv("NEUTTS_SCHED_RECREATE"); return e2 && e2[0] == '1'; }();
    if (recreate) sched_recreate(e); // experimento: scheduler nuevo, sin caches heredadas
    else ggml_backend_sched_reset(e.sched); // clear the allocation of the previous graph
    if (!ggml_backend_sched_alloc_graph(e.sched, gf))
        throw std::runtime_error("ggml: can't allocate the graph (sched)");
    e.alloc_gf = gf;
    e.alloc_fp = fp;
}

// Warm-up ligero del driver/contexto CUDA en el ctor: que la primera
// inferencia no pague la carga del driver ni el primer lanzamiento de kernel.
void warmup_cuda(ggml_backend_t cuda) {
    ggml_init_params p{ggml_tensor_overhead() * 4 + ggml_graph_overhead_custom(4, false), nullptr, true};
    ggml_context * ctx = ggml_init(p);
    if (!ctx) return;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4, false);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * c = ggml_add(ctx, a, b);
    ggml_build_forward_expand(gf, c);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cuda));
    if (ga && ggml_gallocr_alloc_graph(ga, gf)) {
        const float one = 1.0f;
        ggml_backend_tensor_set(a, &one, 0, sizeof(one));
        ggml_backend_tensor_set(b, &one, 0, sizeof(one));
        if (ggml_backend_graph_compute(cuda, gf) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("neuttscpp: warm-up CUDA fallo (primer compute)");
    }
    if (ga) ggml_gallocr_free(ga);
    ggml_free(ctx);
}
} // namespace

// Llamado desde el fork de minitts (Branch::append) antes de ggml_backend_tensor_set:
// garantiza que gf es el grafo asignado en el scheduler (reset+alloc si otro grafo
// ocupaba la epoca). Sin scheduler (CPU puro) es no-op.
std::unique_lock<std::recursive_mutex> neurun_lock_sched(neurun::Compute & c) {
    if (SchedEntry * e = sched_find(c.backend())) return std::unique_lock<std::recursive_mutex>(e->exec_mu);
    return std::unique_lock<std::recursive_mutex>();
}

void neurun_ensure_sched_alloc(neurun::Compute & c, ggml_cgraph * gf) {
    if (!gf) return;
    if (SchedEntry * e = sched_find(c.backend())) sched_ensure_alloc(*e, gf);
}

extern "C" void neuttscpp_set_compute_device(int mode) {
    g_device_mode.store(mode != 0 ? 1 : 0, std::memory_order_release);
}

namespace neurun {

namespace {
struct CpuBackend {
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_set_n_threads_t set_n_threads = nullptr;
    ggml_threadpool_t (*threadpool_new)(ggml_threadpool_params *) = nullptr;
    void (*threadpool_free)(ggml_threadpool_t) = nullptr;
    void (*set_threadpool)(ggml_backend_t, ggml_threadpool_t) = nullptr;
};

const CpuBackend & cpu_backend() {
    static const CpuBackend b = [] {
        CpuBackend c;
        c.dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!c.dev) throw std::runtime_error("ggml: no CPU backend");
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(c.dev);
        auto proc = [&](const char * name) {
            void * f = reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
            if (!f) throw std::runtime_error(std::string("ggml: the CPU backend has no ") + name);
            return f;
        };
        c.set_n_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(proc("ggml_backend_set_n_threads"));
        c.threadpool_new = reinterpret_cast<ggml_threadpool_t (*)(ggml_threadpool_params *)>(proc("ggml_threadpool_new"));
        c.threadpool_free = reinterpret_cast<void (*)(ggml_threadpool_t)>(proc("ggml_threadpool_free"));
        c.set_threadpool = reinterpret_cast<void (*)(ggml_backend_t, ggml_threadpool_t)>(proc("ggml_backend_cpu_set_threadpool"));
        return c;
    }();
    return b;
}
} // namespace

// En Linux el original devuelve 0 (sysctl es de Apple); se replica el efecto.
int performance_cores() { return 0; }

#if defined(__linux__) && !defined(__ANDROID__)
int usable_cpus() {
    cpu_set_t set;
    int n = (int) std::thread::hardware_concurrency();
    if (sched_getaffinity(0, sizeof set, &set) == 0 && CPU_COUNT(&set) > 0) n = CPU_COUNT(&set);
    const int quota = cpu_quota();
    return quota > 0 ? std::min(n, quota) : n;
}
#endif

int cpu_quota(const char * cgroup) {
    const auto read = [&](const char * name, const char * format, long long * a, long long * b) {
        std::FILE * f = std::fopen((std::string(cgroup) + "/" + name).c_str(), "r");
        if (!f) return 0;
        const int n = std::fscanf(f, format, a, b);
        std::fclose(f);
        return n;
    };
    long long quota = 0, period = 0, unused = 0;

    if (read("cpu.max", "%lld %lld", &quota, &period) != 2 &&
        (read("cpu/cpu.cfs_quota_us", "%lld", &quota, &unused) != 1 ||
         read("cpu/cpu.cfs_period_us", "%lld", &period, &unused) != 1))
        return 0;
    return quota > 0 && period > 0 ? (int) std::min((quota + period - 1) / period, 1LL << 20) : 0;
}

int default_threads() {
    const int n = usable_cpus();
    return std::max(1, std::min(n > 0 ? n : 4, 4));
}

int step_threads(int threads) { return std::max(1, threads); }

Compute::Compute(int threads) {
    threads_ = threads > 0 ? threads : default_threads();
    const CpuBackend & cpu = cpu_backend();
    if (want_cuda()) {
        ggml_backend_dev_t dev = cuda_device();
        if (!dev)
            throw std::runtime_error(
                "neuttscpp: device=cuda pero no hay device CUDA (ggml_backend_cuda_reg "
                "sin GPU; revisa -DGGML_CUDA=ON y que libggml-cuda.a este enlazada)");
        ggml_backend_t cpu_be = ggml_backend_dev_init(cpu.dev, nullptr);
        ggml_backend_t cuda_be = ggml_backend_dev_init(dev, nullptr);
        if (!cpu_be || !cuda_be) throw std::runtime_error("ggml: can't create CPU/CUDA backends");
        ggml_backend_t backs[2] = {cuda_be, cpu_be}; // CUDA preferente, CPU fallback por op
        ggml_backend_sched_t sched = ggml_backend_sched_new(backs, nullptr, 2, 32768, false, true);
        if (!sched) throw std::runtime_error("ggml: can't create backend scheduler");
        ggml_threadpool_params tpp = ggml_threadpool_params_default(threads_);
        ggml_threadpool_t tp = cpu.threadpool_new(&tpp);
        if (!tp) throw std::runtime_error("ggml: can't create the compute threads");
        cpu.set_threadpool(cpu_be, tp);
        cpu.set_n_threads(cpu_be, threads_);
        warmup_cuda(cuda_be); // driver+contexto+primer kernel fuera de la 1a inferencia
        backend_ = cpu_be; // buffer type por defecto CPU: buffers persistentes en RAM
        galloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_be));
        if (!galloc_) throw std::runtime_error("ggml: can't create the graph allocator");
        sched_insert(backend_, sched, cuda_be, tp);
        pools_.reserve(1);
        pools_.push_back(Pool{threads_, nullptr}); // dummy para active_threads()
        active_ = &pools_.back();
        return;
    }
    backend_ = ggml_backend_dev_init(cpu.dev, nullptr);
    if (!backend_) throw std::runtime_error("ggml: can't create the CPU backend");
    galloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    if (!galloc_) throw std::runtime_error("ggml: can't create the graph allocator");
    pools_.reserve(static_cast<size_t>(threads_));
    use_threads(threads_);
}

Compute::~Compute() {
    if (ctx_) ggml_free(ctx_);
    if (SchedEntry * ent = sched_find(backend_)) {
        if (g_prof_on && !g_prof_printed) { g_prof_printed = true; prof_print(); }
        ggml_backend_sched_free(ent->sched);
        if (ent->cpu_tp) cpu_backend().threadpool_free(ent->cpu_tp);
        ggml_backend_free(ent->cuda); // A/B fase 7: con GRAPHS=OFF el teardown es seguro
        sched_erase(backend_);
    }
    if (galloc_) ggml_gallocr_free(galloc_);
    if (backend_) ggml_backend_free(backend_);
    for (Pool & p : pools_)
        if (p.tp) cpu_backend().threadpool_free(p.tp);
}

Compute::Pool * Compute::pool(int n) {
    for (Pool & p : pools_)
        if (p.threads == n && p.tp) return &p;
    const CpuBackend & cpu = cpu_backend();
    ggml_threadpool_params tpp = ggml_threadpool_params_default(n);
    Pool p;
    p.threads = n;
    p.tp = cpu.threadpool_new(&tpp);
    if (!p.tp) throw std::runtime_error("ggml: can't create the compute threads");
    pools_.push_back(p);
    return &pools_.back();
}

void Compute::use_threads(int n) {
    if (sched_find(backend_)) { // modo sched: solo hilos del segmento CPU
        if (n > 0) threads_ = std::min(n, threads_);
        cpu_backend().set_n_threads(backend_, threads_);
        if (active_) active_->threads = threads_;
        return;
    }
    n = n > 0 ? std::min(n, threads_) : threads_;
    if (active_ && active_->threads == n && active_->tp) return;
    const CpuBackend & cpu = cpu_backend();
    active_ = pool(n);
    cpu.set_threadpool(backend_, active_->tp);
    cpu.set_n_threads(backend_, n);
}

KeptGraph::~KeptGraph() { static const bool dbg_d = [] { const char * e7 = std::getenv("NEUTTS_DEBUG_ALLOC"); return e7 && e7[0] == '1'; }(); if (dbg_d) std::fprintf(stderr, "[kdtor] this=%p\n", (void *)this); release(); }

void KeptGraph::release() {
    static const bool dbg_rel = [] { const char * e6 = std::getenv("NEUTTS_DEBUG_ALLOC"); return e6 && e6[0] == '1'; }();
    if (dbg_rel) std::fprintf(stderr, "[krelease] this=%p gf=%p meta=%p\n", (void *)this, (void *)gf_, (void *)meta_.get());
    if (gf_) {
        SchedEntry * own = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_sched_mu);
            auto it = g_kept_owner.find(gf_);
            if (it != g_kept_owner.end()) { own = it->second; g_kept_owner.erase(it); }
        }
        if (own) { // liberar el scheduler propio antes que el contexto del grafo
            std::lock_guard<std::recursive_mutex> lk(own->exec_mu);
            if (own->sched) ggml_backend_sched_free(own->sched);
            delete own;
        }
        // El scheduler ya NO tiene asignado este grafo: sin esto, un grafo
        // nuevo alojado en la misma direccion (reuse tras free, tipico al
        // alternar voces) pasaba el chequeo alloc_gf==gf y se computaba
        // sobre los buffers del grafo anterior -> corrupcion de heap.
        std::lock_guard<std::mutex> lk(g_sched_mu);
        for (auto &kv : g_sched)
            if (kv.second.alloc_gf == gf_) { kv.second.alloc_gf = nullptr; kv.second.alloc_fp = 0; }
    }
    std::unique_lock<std::recursive_mutex> lk2;
    if (tl_entry) lk2 = std::unique_lock<std::recursive_mutex>(tl_entry->exec_mu); // no liberar bajo un compute en curso
    if (galloc_) ggml_gallocr_free(galloc_);
    if (ctx_) ggml_free(ctx_);
    galloc_ = nullptr;
    ctx_ = nullptr;
    gf_ = nullptr;
    ready_ = false;
}

ggml_context * KeptGraph::begin(Compute & c, size_t max_nodes) {
    release();
    static const bool dbg_kb = [] { const char * e4 = std::getenv("NEUTTS_DEBUG_ALLOC"); return e4 && e4[0] == '1'; }();
    if (dbg_kb) std::fprintf(stderr, "[kbegin] this=%p\n", (void *)this);
    const size_t size = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    meta_.reset(new uint8_t[size]);
    ggml_init_params p = {size, meta_.get(), true};
    ctx_ = ggml_init(p);
    if (!ctx_) throw std::runtime_error("ggml: can't create a graph context");
    gf_ = ggml_new_graph_custom(ctx_, max_nodes, false);
    galloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c.backend()));
    if (!galloc_) throw std::runtime_error("ggml: can't create the graph allocator");
    // Scheduler propio para este grafo persistente: el reserve_n del scheduler
    // compartido libera buffers que otros KeptGraph (la otra voz) aun referencian.
    if (SchedEntry * shared = sched_find(c.backend())) {
        ggml_backend_t backs[2] = {shared->cuda, shared->cpu};
        if (ggml_backend_sched_t ns = ggml_backend_sched_new(backs, nullptr, 2, 32768, false, true)) {
            auto * own = new SchedEntry();
            own->sched = ns;
            own->cuda = shared->cuda;
            own->cpu = shared->cpu;
            own->cpu_tp = shared->cpu_tp;
            std::lock_guard<std::mutex> lk(g_sched_mu);
            g_kept_owner[gf_] = own;
        }
    }
    tl_entry = sched_find(c.backend()); // para end() (sin Compute)
    return ctx_;
}

void KeptGraph::end() {
    SchedEntry * own = kept_owner_find(gf_);
    std::unique_lock<std::recursive_mutex> lk;
    if (own) lk = std::unique_lock<std::recursive_mutex>(own->exec_mu);
    else if (tl_entry) lk = std::unique_lock<std::recursive_mutex>(tl_entry->exec_mu);
    static const bool dbg_ke = [] { const char * e5 = std::getenv("NEUTTS_DEBUG_ALLOC"); return e5 && e5[0] == '1'; }();
    if (dbg_ke) std::fprintf(stderr, "[kend] this=%p gf=%p\n", (void *)this, (void *)gf_);
    if (own && !is_cpu_only_graph(gf_)) {
        sched_ensure_alloc(*own, gf_); // scheduler propio: ningun otro grafo comparte sus buffers
    } else if (!own && tl_entry && !is_cpu_only_graph(gf_)) {
        sched_ensure_alloc(*tl_entry, gf_); // reset+alloc solo si es otro grafo el asignado
    } else if (!ggml_gallocr_alloc_graph(galloc_, gf_)) {
        throw std::runtime_error("ggml: can't allocate the graph");
    }
    ready_ = true;
}

void KeptGraph::run(Compute & c, int threads) { c.run(gf_, threads); }

void label_graph(ggml_cgraph * gf, const char * label) {
    if (ggml_graph_n_nodes(gf) > 0) ggml_format_name(ggml_graph_node(gf, -1), "prof:%s", label);
}

ggml_context * Compute::graph_ctx(size_t max_nodes) {
    ++graphs_;
    SchedEntry * e = sched_find(backend_);
    std::unique_lock<std::recursive_mutex> lk;
    if (e) lk = std::unique_lock<std::recursive_mutex>(e->exec_mu); // no liberar el ctx bajo un compute en curso del otro hilo (Streamer main/worker comparten Decoder)
    if (e) { e->alloc_gf = nullptr; e->alloc_fp = 0; } // ctx anterior liberado
    if (ctx_) ggml_free(ctx_);
    const size_t size = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    if (meta_size_ < size) {
        meta_.reset(new uint8_t[size]);
        meta_size_ = size;
    }
    ggml_init_params p = {meta_size_, meta_.get(), true};
    ctx_ = ggml_init(p);
    if (!ctx_) throw std::runtime_error("ggml: can't create a graph context");
    return ctx_;
}

void Compute::alloc(ggml_cgraph * gf) {
    SchedEntry * e = kept_owner_find(gf);
    if (!e) e = sched_find(backend_);
    if (e) {
        std::lock_guard<std::recursive_mutex> lk(e->exec_mu);
        if (!is_cpu_only_graph(gf)) {
            sched_ensure_alloc(*e, gf);
            return;
        }
    }
    if (!ggml_gallocr_alloc_graph(galloc_, gf)) throw std::runtime_error("ggml: can't allocate the graph");
}

void Compute::run(ggml_cgraph * gf, int threads) {
    SchedEntry * ent = kept_owner_find(gf);
    if (!ent) ent = sched_find(backend_);
    if (ent) {
        std::unique_lock<std::recursive_mutex> lk(ent->exec_mu);
        if (is_cpu_only_graph(gf)) { // etapa acustica del decoder: CPU pura (sin PCIe)
            const int all = threads_, n = threads > 0 ? std::min(threads, all) : all;
            if (n != all) cpu_backend().set_n_threads(backend_, n);
            const auto pt0 = prof_now();
            const ggml_status st = ggml_backend_graph_compute(backend_, gf);
            prof_record(gf, ent, false, pt0);
            if (n != all) cpu_backend().set_n_threads(backend_, all);
            if (st != GGML_STATUS_SUCCESS) throw std::runtime_error("ggml: graph compute failed (decoder CPU)");
            return;
        }
        sched_ensure_alloc(*ent, gf); // re-asigna el grafo activo si el scheduler tenia otro
        const auto pt0 = prof_now();
        const ggml_status st = ggml_backend_sched_graph_compute(ent->sched, gf);
        prof_record(gf, ent, true, pt0);
        if (st != GGML_STATUS_SUCCESS) throw std::runtime_error("ggml: graph compute failed (sched CUDA+CPU)");
        return;
    }
    const int all = active_->threads, n = threads > 0 ? std::min(threads, all) : all;
    if (n != all) cpu_backend().set_n_threads(backend_, n);
    const ggml_status st = ggml_backend_graph_compute(backend_, gf);
    if (n != all) cpu_backend().set_n_threads(backend_, all);
    if (st != GGML_STATUS_SUCCESS) throw std::runtime_error("ggml: graph compute failed");
}

} // namespace neurun