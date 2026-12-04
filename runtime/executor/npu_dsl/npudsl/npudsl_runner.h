/* Generic whole-model DSL runner: C interface.
 *
 * A model is a manifest (model.json, written by the DSL export) plus its kernels linked into the process. The
 * runner knows no model: it binds parameters by role, fills the layer table, launches the decode/prefill kernels and
 * publishes FP32 logits of the last token. Hosts (the llama.cpp ggml-npu backend, the npudsl_run CLI) use only this
 * header.
 *
 * Lifecycle:
 *   npudsl_model_load      parse + validate the manifest (no device); npudsl_model_load_files for a package whose
 *                          files the host provides (e.g. sections of a container file it maps)
 *   npudsl_runner_create   open the device, check the target, create the kernels, allocate weight memory
 *   (weights)              npudsl_runner_load_package, npudsl_runner_import of every source tensor, or
 *                          writing every npudsl_runner_weight_data region
 *   npudsl_runner_prepare  allocate state/scratch/io, build the layer table and launches
 *   npudsl_runner_eval ... (or npudsl_runner_step + npudsl_runner_logits / npudsl_runner_last_token, and
 *                          npudsl_runner_fill) / npudsl_runner_reset / npudsl_runner_set_position / _snapshot, _restore
 *   npudsl_runner_free
 *
 * Errors: functions returning int return NPUDSL_OK (0) or a negative NPUDSL_E*; the message is available from
 * npudsl_runner_error (or the err buffer of the constructors). A device failure poisons the runner permanently;
 * reset never recovers a poisoned runner. Not thread-safe: one caller at a time per runner.
 * Structures with struct_size are versioned by size: set struct_size = sizeof(T) before passing them in.
 */
#ifndef NPUDSL_RUNNER_H
#define NPUDSL_RUNNER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NPUDSL_RUNNER_API_VERSION 3   /* 2: package files, set_position, snapshots; 3: step, fill, logits on demand */

enum {
    NPUDSL_OK = 0,
    NPUDSL_EINVAL = -1,     /* invalid argument; state unchanged */
    NPUDSL_ESTATE = -2,     /* wrong lifecycle step (e.g. eval before prepare) */
    NPUDSL_EDEVICE = -3,    /* device/submission failure; the runner is now poisoned */
    NPUDSL_EPOISONED = -4,  /* an earlier device failure poisoned the runner */
    NPUDSL_EPACKAGE = -5,   /* package files do not match the manifest */
    NPUDSL_ETARGET = -6,    /* the device does not match the manifest target */
    NPUDSL_ENOMEM = -7,
    NPUDSL_ENOTFOUND = -8,  /* the named source tensor is not part of the model */
};

typedef struct npudsl_model npudsl_model;
typedef struct npudsl_runner npudsl_runner;

typedef struct npudsl_model_info {
    size_t struct_size;
    const char * name;          /* manifest strings, valid while the model lives */
    const char * arch;
    const char * device_key;
    uint32_t tiles, shaves_per_tile;
    uint32_t vocab, max_seq, max_tokens, n_layers;
    uint32_t n_weights;         /* weights the host must provide (npudsl_model_weight) */
    uint32_t n_sources;         /* source tensors the host imports (0: none); fills the manifest declares are the runner's */
    const char * source_format; /* e.g. "gguf"; NULL without sources */
    const char * source_arch;
    const char * source_tokens;     /* the source whose row lookup carries the input token ids */
    const char * source_logits;     /* the host graph node receiving the last token's logits */
    const char * source_positions;  /* "rope" or "" */
} npudsl_model_info;

typedef struct npudsl_weight_info {
    size_t struct_size;
    const char * name;
    int32_t layer;              /* -1: global */
    uint64_t bytes;
} npudsl_weight_info;

typedef struct npudsl_source_info {
    size_t struct_size;
    const char * name;
    uint32_t n_types;
    const char * const * types; /* accepted element types (ggml type names) */
    uint32_t n_dims;
    int64_t ne[4];              /* innermost first, trailing dimensions 1 */
} npudsl_source_info;

typedef struct npudsl_state_info {
    size_t struct_size;
    const char * name;
    int32_t layer;
    uint64_t bytes;
    void * data;                /* host-visible; valid after prepare, while the runner lives */
} npudsl_state_info;

typedef struct npudsl_runner_options {
    size_t struct_size;
    uint32_t n_ctx;             /* logical context limit, 0 = manifest max_seq */
} npudsl_runner_options;

typedef struct npudsl_counts {
    size_t struct_size;
    uint64_t prefill, decode, kernels;   /* attempted submissions, cumulative across reset */
} npudsl_counts;

typedef struct npudsl_timing {
    size_t struct_size;
    uint64_t device_us;         /* last eval: submission, wait and status check */
    uint64_t publish_us;        /* last eval: logits read out of NPU memory, checked and converted (a step with a
                                   kernel argmax reads one logit; npudsl_runner_logits adds the rest when it runs) */
} npudsl_timing;

/* Where setting a runner up went (create .. prepare), for diagnostics. */
typedef struct npudsl_setup_stats {
    size_t struct_size;
    uint64_t create_us;         /* npudsl_runner_create: allocations, the initial zero fill, kernels, fills */
    uint64_t zero_us;           /* zero-filling state, scratch and io memory (in create and prepare) */
    uint64_t import_us;         /* npudsl_runner_import calls, summed */
    uint64_t import_bytes;      /* source bytes they converted */
    uint32_t import_calls;
    uint32_t threads;           /* conversion threads (NPUDSL_IMPORT_THREADS, default: hardware threads) */
    uint64_t prepare_us;
} npudsl_setup_stats;

/* A model package's files (model.json, npu<key>_<kernel>.elf, blob package files) where the host keeps them.
 * get(ctx, name) sets *data / *bytes to the whole file and returns NPUDSL_OK, or returns NPUDSL_ENOTFOUND; the
 * memory stays valid until release(ctx) (may be NULL), which is called once, when the last model and runner using the
 * files are freed -- also when npudsl_model_load_files fails. Kernel ELFs are copied; blob package files are read
 * during npudsl_runner_load_package only. `label` names the container in messages (copied; may be NULL). */
typedef struct npudsl_files {
    size_t struct_size;
    void * ctx;
    int (*get)(void * ctx, const char * name, const void ** data, uint64_t * bytes);
    void (*release)(void * ctx);
    const char * label;
} npudsl_files;

uint32_t npudsl_runner_api_version(void);

int npudsl_model_load(const char * manifest_path, npudsl_model ** out, char * err, size_t err_size);
int npudsl_model_parse(const char * manifest_text, size_t size, npudsl_model ** out, char * err, size_t err_size);
/* "model.json" of the host's package files; its kernels and blob package are read from the same files. */
int npudsl_model_load_files(const npudsl_files * files, npudsl_model ** out, char * err, size_t err_size);
void npudsl_model_free(npudsl_model * model);
/* 1 if the manifest declares a blob package (npudsl_runner_load_package can fill every weight). */
int npudsl_model_has_package(const npudsl_model * model);
/* Where model.json came from ("" when parsed from text); valid while the model lives. */
const char * npudsl_model_origin(const npudsl_model * model);
int npudsl_model_get_info(const npudsl_model * model, npudsl_model_info * out);
int npudsl_model_weight(const npudsl_model * model, uint32_t index, npudsl_weight_info * out);
/* Index of a weight by (layer, name), or -1. */
int64_t npudsl_model_find_weight(const npudsl_model * model, int32_t layer, const char * name);

int npudsl_model_source(const npudsl_model * model, uint32_t index, npudsl_source_info * out);
int64_t npudsl_model_find_source(const npudsl_model * model, const char * name);
/* 1 if `name` is a source of the model accepting this element type and shape (ne innermost first, n_dims <= 4). */
int npudsl_model_source_accepts(const npudsl_model * model, const char * name, const char * type,
                                const int64_t * ne, uint32_t n_dims);

/* Probe the NPU without creating a runner: its generation key and tile count. */
int npudsl_device_probe(char * key, size_t key_size, uint32_t * tiles, char * err, size_t err_size);

/* The runner keeps its own copy of the model; the model may be freed afterwards. */
int npudsl_runner_create(const npudsl_model * model, const npudsl_runner_options * options,
                         npudsl_runner ** out, char * err, size_t err_size);
void npudsl_runner_free(npudsl_runner * runner);
const char * npudsl_runner_error(const npudsl_runner * runner);

/* Host-writable, NPU-visible memory of weight `index` (npudsl_model_weight order); NULL on error. */
void * npudsl_runner_weight_data(npudsl_runner * runner, uint32_t index, uint64_t * bytes);
/* Fill every weight from the manifest's blob package in `directory`, or (directory NULL) in the model's own package
 * files (the directory of its model.json, or the host files it was loaded from). */
int npudsl_runner_load_package(npudsl_runner * runner, const char * directory);
/* Convert one whole source tensor into its weight region (manifest sources section). Each source is imported once.
 * NPUDSL_ENOTFOUND: not a source of this model; NPUDSL_EINVAL: wrong type, shape or size. */
int npudsl_runner_import(npudsl_runner * runner, const char * name, const char * type, const int64_t * ne,
                         uint32_t n_dims, const void * data, uint64_t bytes);
uint32_t npudsl_runner_pending_sources(const npudsl_runner * runner);
/* Requires every source imported when the model has sources and no package was loaded. */
int npudsl_runner_prepare(npudsl_runner * runner);

/* Evaluate `n` tokens at `pos` (== npudsl_runner_position); write the last token's `n_vocab` FP32 logits (after the
 * model's logit softcap, if it has one). n == 1 runs the decode kernel, n > 1 the prefill kernel (a prefill kernel that
 * only fills the caches runs over the first n - 1, the decode kernel over the last). Argument errors leave all state
 * unchanged. */
int npudsl_runner_eval(npudsl_runner * runner, const uint32_t * tokens, size_t n, size_t pos,
                       float * logits, size_t n_vocab);
/* npudsl_runner_eval without publishing: the last token's logits stay in NPU memory until npudsl_runner_logits copies,
 * checks and converts them or the next evaluation, reset, rewind or restore drops them. A greedy host reads
 * npudsl_runner_last_token instead and reads no logits (NPU memory is slow for the host): with a kernel argmax
 * (token_out) the step checks only that token's logit, so a NaN that reached the hidden state is NPUDSL_EDEVICE here
 * and a lone nonfinite logit elsewhere only at npudsl_runner_logits; without one, it copies and checks them all. */
int npudsl_runner_step(npudsl_runner * runner, const uint32_t * tokens, size_t n, size_t pos);
/* Evaluate `n` tokens at `pos` for their state only (a prompt chunk whose logits nobody reads): a prefill kernel that
 * only fills the caches takes all n (no decode launch for the last); afterwards there are no logits and no token. */
int npudsl_runner_fill(npudsl_runner * runner, const uint32_t * tokens, size_t n, size_t pos);
/* The last step's (or eval's) `n_vocab` FP32 logits, after the softcap; NPUDSL_ESTATE when there are none. The first
 * call after a step copies them out of NPU memory and checks every value (NPUDSL_EDEVICE, poisoning, if one is not
 * finite). */
int npudsl_runner_logits(npudsl_runner * runner, float * logits, size_t n_vocab);
int npudsl_runner_reset(npudsl_runner * runner);   /* all state zero again (positional states: only the positions written since the last reset), position 0; counters kept */
/* Move back to `pos` (<= npudsl_runner_position): the state becomes the state of the first `pos` tokens, as if the
 * later ones had never been evaluated (positional states exactly; KV caches the kernels read masked past the position
 * keep those positions). pos 0 is a reset; any other pos needs npudsl_runner_can_rewind_to, else NPUDSL_ESTATE
 * (recurrent state cannot go back; a sliding-window ring cannot once later positions overwrote its window). */
int npudsl_runner_set_position(npudsl_runner * runner, size_t pos);
int npudsl_runner_rewindable(const npudsl_runner * runner);   /* 1: set_position works for every pos; 0 before prepare */
int npudsl_runner_can_rewind_to(const npudsl_runner * runner, size_t pos);   /* 1: set_position(pos) works now */
/* The state at the current position as an opaque byte string (positional states: only the positions in use), to
 * restore into this runner or another of the same model later, e.g. when a host switches between conversations.
 * snapshot_bytes is the exact size of the snapshot of the current position (0 before prepare). */
uint64_t npudsl_runner_snapshot_bytes(const npudsl_runner * runner);
int npudsl_runner_snapshot(npudsl_runner * runner, void * dst, uint64_t bytes);
int npudsl_runner_restore(npudsl_runner * runner, const void * src, uint64_t bytes);   /* position = the snapshot's */

size_t npudsl_runner_position(const npudsl_runner * runner);
int npudsl_runner_poisoned(const npudsl_runner * runner);
uint32_t npudsl_runner_n_ctx(const npudsl_runner * runner);
int npudsl_runner_counts(const npudsl_runner * runner, npudsl_counts * out);
int npudsl_runner_last_timing(const npudsl_runner * runner, npudsl_timing * out);
int npudsl_runner_setup_stats(const npudsl_runner * runner, npudsl_setup_stats * out);
/* The kernel's own argmax of the last eval or step (token_out io, before any softcap, which keeps the order), or -1
 * if that evaluation's kernel has none or it was a fill. */
int64_t npudsl_runner_last_token(const npudsl_runner * runner);
uint32_t npudsl_runner_state_count(const npudsl_runner * runner);
int npudsl_runner_state(const npudsl_runner * runner, uint32_t index, npudsl_state_info * out);

#ifdef __cplusplus
}
#endif

#endif /* NPUDSL_RUNNER_H */
