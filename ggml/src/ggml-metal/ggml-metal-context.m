#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>

#include <stdlib.h>
#include <math.h>

#include "bridge.h"
#include "ggml-expert-profile.h"

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8
#define GGML_METAL_MAX_PROFILE_COMMAND_BUFFERS 1024

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

enum ggml_metal_profile_group {
    GGML_METAL_PROFILE_GROUP_NONE,
    GGML_METAL_PROFILE_GROUP_ROUTER,
    GGML_METAL_PROFILE_GROUP_RESIDENT,
    GGML_METAL_PROFILE_GROUP_MISSING,
    GGML_METAL_PROFILE_GROUP_AGGREGATE,
    GGML_METAL_PROFILE_GROUP_ATTENTION,
    GGML_METAL_PROFILE_GROUP_SHARED,
    GGML_METAL_PROFILE_GROUP_OUTPUT,
    GGML_METAL_PROFILE_GROUP_OTHER,
    GGML_METAL_PROFILE_GROUP_FULL,
    GGML_METAL_PROFILE_GROUP_LINEAR,
    GGML_METAL_PROFILE_GROUP_QKV,
    GGML_METAL_PROFILE_GROUP_STATE,
    GGML_METAL_PROFILE_GROUP_CONV,
    GGML_METAL_PROFILE_GROUP_HC,
    GGML_METAL_PROFILE_GROUP_NORM,
    GGML_METAL_PROFILE_GROUP_PROJECTION,
    GGML_METAL_PROFILE_GROUP_GATE,
    GGML_METAL_PROFILE_GROUP_VOCAB,
};

struct ggml_metal_profile_command_buffer {
    id<MTLCommandBuffer> obj;
    uint64_t cycle;
    uint64_t sequence;
    int32_t layer;
    enum ggml_metal_profile_group group;
};

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy; // for async copies

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_fusion;
    bool use_concurrency;
    bool use_graph_optimize;

    int debug_graph;
    int debug_fusion;

    // how many times a given op was fused
    uint64_t fuse_cnt[GGML_OP_COUNT];

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    id<MTLBuffer> router;
    id<MTLSharedEvent> mapped;
    uint64_t router_value;
    int decode_rows;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers
    int n_nodes_0;      // number of nodes submitted by the main thread
    int n_nodes_1;      // remaining number of nodes submitted by the n_cb threads
    int n_nodes_per_cb;

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // Profiling retains only a bounded rolling window of decode command buffers.
    struct ggml_metal_profile_command_buffer profile_cmd_bufs[GGML_METAL_MAX_PROFILE_COMMAND_BUFFERS];
    size_t n_profile_cmd_bufs;
    uint64_t profile_last_gpu_cycle;
    uint64_t profile_next_gpu_sequence;
    uint64_t profile_last_gpu_sequence;
    double profile_last_gpu_end_time;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;
};

static void ggml_metal_profile_harvest_completed(ggml_metal_t ctx);
static void ggml_metal_profile_set_group_metrics(enum ggml_metal_profile_group group,
        ggml_expert_io_metrics * delta, bool valid_timestamp);

static void ggml_metal_profile_release_all(ggml_metal_t ctx) {
    for (size_t i = 0; i < ctx->n_profile_cmd_bufs; ++i) {
        struct ggml_metal_profile_command_buffer * entry = &ctx->profile_cmd_bufs[i];
        if ([entry->obj status] == MTLCommandBufferStatusError) {
            ggml_expert_io_metrics delta = {0};
            delta.metal_gpu_command_error = 1;
            ggml_expert_io_profile_record_for_cycle(entry->cycle, entry->layer, &delta);
        }
        [entry->obj release];
        ctx->profile_cmd_bufs[i].obj = nil;
    }
    ctx->n_profile_cmd_bufs = 0;
    ctx->profile_last_gpu_cycle = 0;
    ctx->profile_last_gpu_sequence = 0;
    ctx->profile_last_gpu_end_time = 0.0;
}

static void ggml_metal_profile_set_group_metrics(enum ggml_metal_profile_group group,
        ggml_expert_io_metrics * delta, bool valid_timestamp) {
    if (!delta) return;
    switch (group) {
#define GGML_METAL_PROFILE_GROUP_CASE(group_name, category) \
        case GGML_METAL_PROFILE_GROUP_##group_name: \
            if (valid_timestamp) { \
                delta->metal_op_##category##_count = 1; \
                delta->metal_op_##category##_us = delta->metal_gpu_segment_us; \
            } else { \
                delta->metal_op_##category##_lost = 1; \
            } \
            break;
        GGML_METAL_PROFILE_GROUP_CASE(ROUTER, router)
        GGML_METAL_PROFILE_GROUP_CASE(RESIDENT, resident)
        GGML_METAL_PROFILE_GROUP_CASE(MISSING, missing)
        GGML_METAL_PROFILE_GROUP_CASE(AGGREGATE, aggregate)
        GGML_METAL_PROFILE_GROUP_CASE(ATTENTION, attention)
        GGML_METAL_PROFILE_GROUP_CASE(SHARED, shared)
        GGML_METAL_PROFILE_GROUP_CASE(OUTPUT, output)
        GGML_METAL_PROFILE_GROUP_CASE(OTHER, other)
        GGML_METAL_PROFILE_GROUP_CASE(FULL, full)
        GGML_METAL_PROFILE_GROUP_CASE(LINEAR, linear)
        GGML_METAL_PROFILE_GROUP_CASE(QKV, qkv)
        GGML_METAL_PROFILE_GROUP_CASE(STATE, state)
        GGML_METAL_PROFILE_GROUP_CASE(CONV, conv)
        GGML_METAL_PROFILE_GROUP_CASE(HC, hc)
        GGML_METAL_PROFILE_GROUP_CASE(NORM, norm)
        GGML_METAL_PROFILE_GROUP_CASE(PROJECTION, projection)
        GGML_METAL_PROFILE_GROUP_CASE(GATE, gate)
        GGML_METAL_PROFILE_GROUP_CASE(VOCAB, vocab)
#undef GGML_METAL_PROFILE_GROUP_CASE
        case GGML_METAL_PROFILE_GROUP_NONE:
            break;
    }
}

static void ggml_metal_profile_track_command_buffer_group(ggml_metal_t ctx,
        id<MTLCommandBuffer> cmd_buf, uint64_t cycle, int32_t layer,
        enum ggml_metal_profile_group group) {
    if (cycle == 0) return;

    uint64_t sequence = ++ctx->profile_next_gpu_sequence;
    if (sequence == 0) sequence = ++ctx->profile_next_gpu_sequence;
    ggml_expert_io_metrics delta = {0};
    delta.metal_gpu_segment_submitted = 1;
    if (ctx->n_profile_cmd_bufs >= GGML_METAL_MAX_PROFILE_COMMAND_BUFFERS) {
        delta.metal_gpu_profile_overflow = 1;
        ggml_expert_io_profile_record_for_cycle(cycle, layer, &delta);
        return;
    }

    ggml_expert_io_profile_record_for_cycle(cycle, layer, &delta);
    ctx->profile_cmd_bufs[ctx->n_profile_cmd_bufs++] = (struct ggml_metal_profile_command_buffer) {
        .obj = [cmd_buf retain],
        .cycle = cycle,
        .sequence = sequence,
        .layer = layer,
        .group = group,
    };
}

static void ggml_metal_profile_track_command_buffer(ggml_metal_t ctx,
        id<MTLCommandBuffer> cmd_buf, uint64_t cycle, int32_t layer) {
    ggml_metal_profile_track_command_buffer_group(ctx, cmd_buf, cycle, layer,
            GGML_METAL_PROFILE_GROUP_NONE);
}

static void ggml_metal_profile_harvest_completed(ggml_metal_t ctx) {
    size_t consumed = 0;
    while (consumed < ctx->n_profile_cmd_bufs) {
        struct ggml_metal_profile_command_buffer * entry = &ctx->profile_cmd_bufs[consumed];
        id<MTLCommandBuffer> cmd_buf = entry->obj;
        const MTLCommandBufferStatus status = [cmd_buf status];
        if (status != MTLCommandBufferStatusCompleted && status != MTLCommandBufferStatusError) {
            break;
        }

        if (status == MTLCommandBufferStatusCompleted) {
            // Metal GPU timestamps are valid only after command-buffer completion.
            const double start = [cmd_buf GPUStartTime];
            const double end = [cmd_buf GPUEndTime];
            ggml_expert_io_metrics delta = {0};
            if (isfinite(start) && isfinite(end) && start > 0.0 && end >= start && end > 0.0) {
                delta.metal_gpu_segment_count = 1;
                delta.metal_gpu_segment_us = (uint64_t) ((end - start) * 1000000.0 + 0.5);
                ggml_metal_profile_set_group_metrics(entry->group, &delta, true);
                if (ctx->profile_last_gpu_cycle == entry->cycle &&
                        entry->sequence == ctx->profile_last_gpu_sequence + 1 &&
                        start >= ctx->profile_last_gpu_end_time) {
                    delta.metal_gpu_gap_count = 1;
                    delta.metal_gpu_gap_us = (uint64_t) ((start - ctx->profile_last_gpu_end_time) * 1000000.0 + 0.5);
                }
                ctx->profile_last_gpu_cycle = entry->cycle;
                ctx->profile_last_gpu_sequence = entry->sequence;
                ctx->profile_last_gpu_end_time = end;
            } else {
                delta.metal_gpu_timestamp_invalid = 1;
                ggml_metal_profile_set_group_metrics(entry->group, &delta, false);
            }
            ggml_expert_io_profile_record_for_cycle(entry->cycle, entry->layer, &delta);
        } else if (status == MTLCommandBufferStatusError) {
            ggml_expert_io_metrics delta = {0};
            delta.metal_gpu_command_error = 1;
            ggml_expert_io_profile_record_for_cycle(entry->cycle, entry->layer, &delta);
        }

        [cmd_buf release];
        entry->obj = nil;
        ++consumed;
    }

    if (consumed > 0) {
        const size_t remaining = ctx->n_profile_cmd_bufs - consumed;
        memmove(ctx->profile_cmd_bufs, ctx->profile_cmd_bufs + consumed,
                remaining * sizeof(ctx->profile_cmd_bufs[0]));
        ctx->n_profile_cmd_bufs = remaining;
    }
}

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
    // Show all the Metal device instances in the system
    NSArray * devices = MTLCopyAllDevices();
    for (id<MTLDevice> device in devices) {
        GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
    }
    [devices release]; // since it was created by a *Copy* C method
#endif

    // init context
    ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

    id<MTLDevice> device = ggml_metal_device_get_obj(dev);

    GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

    // TODO: would it be better to have one queue for the backend and one queue for the device?
    //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
    //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
    id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
    if (queue == nil) {
        GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
        return NULL;
    }

    res->dev = dev;
    res->lib = ggml_metal_device_get_library(dev);
    if (res->lib == NULL) {
        GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
        GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

        res->lib = ggml_metal_library_init(dev);
        if (res->lib == NULL) {
            GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

            free(res);

            return NULL;
        }
    }

    res->ev_cpy = ggml_metal_device_event_init(dev);

    const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

    snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

    res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

    res->use_fusion      = getenv("GGML_METAL_FUSION_DISABLE") == nil;
    res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

    {
        const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
        res->debug_graph = val ? atoi(val) : 0;
    }

    {
        const char * val = getenv("GGML_METAL_FUSION_DEBUG");
        res->debug_fusion = val ? atoi(val) : 0;
    }

    res->use_graph_optimize = true;

    if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
        res->use_graph_optimize = false;
    }

    memset(res->fuse_cnt, 0, sizeof(res->fuse_cnt));

    GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, res->use_fusion         ? "true" : "false");
    GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
    GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

    res->capture_compute = 0;
    res->capture_started = false;
    res->capture_scope = nil;

    {
        const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
        if (val) {
            res->capture_compute = atoi(val);
        }
    }

    res->has_error = false;

    res->gf = nil;
    res->encode_async = nil;
    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        res->cmd_bufs[i].obj = nil;
    }

    res->cmd_bufs_ext = [[NSMutableArray alloc] init];

    res->cmd_buf_last = nil;

    res->pipelines_ext = ggml_metal_pipelines_init();

    return res;
}

void ggml_metal_free(ggml_metal_t ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    ggml_metal_profile_release_all(ctx);

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];
    [ctx->router release];
    [ctx->mapped release];

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ctx->debug_fusion > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);
        for (int i = 0; i < GGML_OP_COUNT; i++) {
            if (ctx->fuse_cnt[i] == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_op_name((enum ggml_op) i), ctx->fuse_cnt[i]);
        }
    }

    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
    }

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                ggml_metal_profile_release_all(ctx);
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (ctx->cmd_bufs_ext.count > 0) {
        for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, (int) i, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }

                // release this and all remaining command buffers before returning
                for (size_t j = i; j < ctx->cmd_bufs_ext.count; ++j) {
                    [ctx->cmd_bufs_ext[j] release];
                }
                [ctx->cmd_bufs_ext removeAllObjects];

                ctx->has_error = true;
                ggml_metal_profile_release_all(ctx);
                return;
            }

            [cmd_buf release];
        }

        [ctx->cmd_bufs_ext removeAllObjects];
    }

    // synchronize already waited for cmd_buf_last and verified the submitted buffers.
    // Read timestamps now without introducing another wait.
    ggml_metal_profile_harvest_completed(ctx);
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    @autoreleasepool {
        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:buf_dst
              destinationOffset:0
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];
        [buf_dst release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

// Keep published IDs, CPU-mapped slots and GPU-resolved hits in three
// separate regions, away from graph scratch still in use by Metal.
enum { QWEN4_ROUTER_WORDS = 64, QWEN4_ROUTER_BYTES = QWEN4_ROUTER_WORDS * sizeof(uint32_t) };

static bool is_decode_map(const struct ggml_tensor * t) {
    return (t->op == GGML_OP_MAP_CUSTOM1 || t->op == GGML_OP_MAP_CUSTOM2) &&
           t->op_params[GGML_MOE_SLOT_MARKER_PARAM] == GGML_MOE_SLOT_MARKER &&
           t->op_params[GGML_MOE_PIPELINE_PARAM] == GGML_MOE_PIPELINE;
}

static int next_decode_map(struct ggml_cgraph * gf, int from) {
    for (int i = from; i < gf->n_nodes; ++i) {
        if (is_decode_map(gf->nodes[i])) return i;
    }
    return gf->n_nodes;
}

static int next_missing(struct ggml_cgraph * gf, int from, int end) {
    for (int i = from; i < end; ++i) {
        struct ggml_tensor * t = gf->nodes[i];
        if (t->op == GGML_OP_MUL_MAT_ID && t->op_params[GGML_MOE_PHASE_PARAM] == GGML_MOE_PHASE_MISSING) return i;
    }
    return end;
}

static int32_t decode_layer_id(struct ggml_cgraph * gf, int first, int end) {
    for (int i = first; i < end; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        if (t->op != GGML_OP_MUL_MAT_ID || !t->src[0]) continue;

        const char * block = strstr(t->src[0]->name, "blk.");
        if (!block) continue;

        char * endptr = NULL;
        const long layer = strtol(block + 4, &endptr, 10);
        if (endptr == block + 4 || *endptr != '.' || layer < 0 || layer >= GGML_EXPERT_IO_MAX_LAYERS) {
            continue;
        }

        return (int32_t) layer;
    }

    return -1;
}

static void profile_decode_layer(uint64_t cycle, int32_t layer, const ggml_expert_io_metrics * delta) {
    if (cycle != 0) {
        ggml_expert_io_profile_record_for_cycle(cycle, layer, delta);
    }
}

static void encode_ops(ggml_metal_t ctx, struct ggml_cgraph * gf, int first, int end,
                       id<MTLCommandBuffer> cmd, size_t offset) {
    ggml_metal_op_t ops = ggml_metal_op_init(ctx->dev, cmd, gf, first, end, ctx->use_fusion,
            ctx->use_concurrency, ctx->capture_compute, ctx->debug_graph, ctx->debug_fusion);
    ggml_metal_op_qwen4(ops, (struct ggml_metal_buffer_id) { ctx->router, offset }, ctx->decode_rows);
    for (int i = 0; i < ggml_metal_op_n_nodes(ops);) {
        const int n = ggml_metal_op_encode(ops, i);
        GGML_ASSERT(n > 0);
        i += n;
    }
    ggml_metal_op_free(ops);
}

static id<MTLCommandBuffer> encode_range(ggml_metal_t ctx, struct ggml_cgraph * gf, int first, int end, bool ahead) {
    id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
    id<MTLCommandBuffer> cmd = [queue commandBufferWithUnretainedReferences];
    if (first > 0 && is_decode_map(gf->nodes[first-1])) {
        [cmd encodeWaitForEvent:ctx->mapped value:ctx->router_value];
    }
    const int missing = next_missing(gf, first, end);
    if (missing < end) {
        uint64_t value = 0;
        void * ticket = les_io_lookup(gf->nodes[missing]->src[0]->data, &value);
        if (ticket) les_io_encode_wait(ticket, value + ahead, cmd);
    }
    encode_ops(ctx, gf, first, end, cmd, QWEN4_ROUTER_BYTES);
    return cmd;
}

struct ggml_metal_node_range {
    int first;
    int end;
    bool found;
    enum ggml_metal_profile_group group;
};

static struct ggml_metal_node_range find_phase_range(struct ggml_cgraph * gf, int first, int end, int phase) {
    struct ggml_metal_node_range range = { .first = end, .end = end, .found = false };
    for (int i = first; i < end; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        if (t->op != GGML_OP_MUL_MAT_ID || t->op_params[GGML_MOE_PHASE_PARAM] != phase) continue;
        if (!range.found) range.first = i;
        range.end = i + 1;
        range.found = true;
    }
    return range;
}

static int find_named_layer_node(struct ggml_cgraph * gf, int first, int end,
        const char * name, int32_t layer) {
    char expected[GGML_MAX_NAME];
    snprintf(expected, sizeof(expected), "%s-%d", name, layer);
    for (int i = first; i < end; ++i) {
        if (strcmp(gf->nodes[i]->name, expected) == 0) return i;
    }
    return -1;
}

static int find_named_layer_node_after(struct ggml_cgraph * gf, int first, int end,
        const char * name, int32_t layer, int after) {
    return find_named_layer_node(gf, MAX(first, after), end, name, layer);
}

static int find_named_node(struct ggml_cgraph * gf, int first, int end, const char * name) {
    for (int i = first; i < end; ++i) {
        if (strcmp(gf->nodes[i]->name, name) == 0) return i;
    }
    return -1;
}

#define GGML_METAL_MAX_EXTRA_PROFILE_RANGES 24

static void add_profile_range(struct ggml_metal_node_range * ranges, size_t * count,
        int first, int end, enum ggml_metal_profile_group group) {
    if (!ranges || !count || first < 0 || first >= end ||
            *count >= GGML_METAL_MAX_EXTRA_PROFILE_RANGES) return;
    ranges[(*count)++] = (struct ggml_metal_node_range) {
        .first = first,
        .end = end,
        .found = true,
        .group = group,
    };
}

static bool profile_node_references(const struct ggml_tensor * t, const char * name) {
    if (!t || !name) return false;
    if (strstr(t->name, name)) return true;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (t->src[s] && strstr(t->src[s]->name, name)) return true;
    }
    return false;
}

static int find_profile_weight_node(struct ggml_cgraph * gf, int first, int end,
        int32_t layer, const char * weight) {
    char expected[GGML_MAX_NAME];
    snprintf(expected, sizeof(expected), "blk.%d.%s", layer, weight);
    for (int i = first; i < end; ++i) {
        if (gf->nodes[i]->op == GGML_OP_MUL_MAT && profile_node_references(gf->nodes[i], expected)) {
            return i;
        }
    }
    return -1;
}

static void add_qwen4_profile_ranges(struct ggml_cgraph * gf, int first, int end,
        int32_t layer, struct ggml_metal_node_range * ranges, size_t * count) {
    if (layer < 0 || first >= end) return;

    const int next_layer = layer + 1;
    if (next_layer < GGML_EXPERT_IO_MAX_LAYERS) {
        // The old layer's named output is the single HC combine op. Keep PLE
        // nodes and other unmarked work in the existing attention remainder.
        const int l_last = find_named_layer_node(gf, first, end, "l_last", layer);
        add_profile_range(ranges, count, l_last, l_last + 1, GGML_METAL_PROFILE_GROUP_HC);

        // Name exact HC mixer outputs; the preceding RMSNorm/weight-scale pair
        // is included only when it is the adjacent, marked HC input path.
        int hc_norm = find_named_layer_node(gf, first, end, "hc_norm", next_layer);
        const int hc_combine = find_named_layer_node(gf, first, end, "hc_combine", next_layer);
        if (hc_norm >= 0 && (hc_combine < 0 || hc_norm < hc_combine)) {
            const int hc_mixed = find_named_layer_node_after(gf, first, end,
                    "hc_mixed", next_layer, hc_norm + 1);
            int hc_start = hc_norm;
            if (hc_norm >= first + 2 && gf->nodes[hc_norm - 2]->op == GGML_OP_RMS_NORM &&
                    gf->nodes[hc_norm - 1]->op == GGML_OP_MUL &&
                    profile_node_references(gf->nodes[hc_norm - 1], "hc_attn_norm.weight")) {
                hc_start = hc_norm - 2;
            }
            if (hc_mixed >= 0) {
                add_profile_range(ranges, count, hc_start, hc_mixed + 1, GGML_METAL_PROFILE_GROUP_HC);
            }
        }
        if (hc_combine >= 0) {
            const int hc_mixed = find_named_layer_node_after(gf, first, end,
                    "hc_mixed", next_layer, hc_combine + 1);
            if (hc_mixed >= 0) {
                add_profile_range(ranges, count, hc_combine, hc_mixed + 1, GGML_METAL_PROFILE_GROUP_HC);
            }
        }

        const int qkv_start = find_profile_weight_node(gf, first, end, next_layer,
                "attn_qkv_gate.weight");
        const int qkv_output = find_named_layer_node(gf, first, end,
                "linear_attn_qkv_mixed", next_layer);
        const int linear_output = find_named_layer_node(gf, first, end,
                "linear_attn_out", next_layer);
        struct ggml_metal_node_range linear = { .found = false };
        if (qkv_start >= 0 && linear_output >= qkv_start) {
            linear = (struct ggml_metal_node_range) {
                .first = qkv_start,
                .end = linear_output + 1,
                .found = true,
                .group = GGML_METAL_PROFILE_GROUP_LINEAR,
            };
        }
        if (qkv_start >= 0 && qkv_output >= qkv_start) {
            add_profile_range(ranges, count, qkv_start, qkv_output + 1, GGML_METAL_PROFILE_GROUP_QKV);
        }

        char recurrent_cache[64];
        snprintf(recurrent_cache, sizeof(recurrent_cache), "cache_r_l%d", next_layer);
        if (qkv_start > first) {
            for (int i = first; i < qkv_start; ++i) {
                if (profile_node_references(gf->nodes[i], recurrent_cache)) {
                    add_profile_range(ranges, count, i, qkv_start, GGML_METAL_PROFILE_GROUP_STATE);
                    break;
                }
            }
        }
        if (qkv_output >= 0 && linear_output > qkv_output) {
            for (int i = qkv_output + 1; i <= linear_output; ++i) {
                if (gf->nodes[i]->op == GGML_OP_CPY &&
                        profile_node_references(gf->nodes[i], recurrent_cache)) {
                    add_profile_range(ranges, count, i, i + 1, GGML_METAL_PROFILE_GROUP_STATE);
                }
            }
        }

        const int conv = find_named_layer_node(gf, first, end, "conv_output_silu", next_layer);
        add_profile_range(ranges, count, conv, conv + 1, GGML_METAL_PROFILE_GROUP_CONV);
        const int step = find_named_layer_node(gf, first, end, "qwen4_step", next_layer);
        add_profile_range(ranges, count, step, step + 1, GGML_METAL_PROFILE_GROUP_STATE);

        if (linear.found) {
            // Mark only distinct projections inside the linear block. The
            // remaining nodes stay in the broad linear attention group.
            const int beta_alpha = find_profile_weight_node(gf, linear.first, linear.end,
                    next_layer, "ssm_beta_alpha.weight");
            const int linear_projection = find_profile_weight_node(gf, linear.first,
                    linear.end, next_layer, "ssm_out.weight");
            add_profile_range(ranges, count, beta_alpha, beta_alpha + 1,
                    GGML_METAL_PROFILE_GROUP_PROJECTION);
            add_profile_range(ranges, count, linear_projection, linear_projection + 1,
                    GGML_METAL_PROFILE_GROUP_PROJECTION);

            for (int i = linear.first; i < linear.end; ++i) {
                const struct ggml_tensor * t = gf->nodes[i];
                if (t->op == GGML_OP_RMS_NORM && i + 1 < linear.end &&
                        gf->nodes[i + 1]->op == GGML_OP_MUL && gf->nodes[i + 1]->src[0] == t &&
                        profile_node_references(gf->nodes[i + 1], "ssm_norm.weight")) {
                    add_profile_range(ranges, count, i, i + 2, GGML_METAL_PROFILE_GROUP_NORM);
                }
                if ((strcmp(t->name, "q_conv_predelta") == 0 || strcmp(t->name, "k_conv_predelta") == 0 ||
                        strstr(t->name, "q_conv_predelta-") || strstr(t->name, "k_conv_predelta-")) &&
                        t->op == GGML_OP_L2_NORM) {
                    add_profile_range(ranges, count, i, i + 1, GGML_METAL_PROFILE_GROUP_NORM);
                }
            }
        }

        const int full_start = find_named_layer_node(gf, first, end, "Qcur_full", next_layer);
        const int full_end = find_named_layer_node(gf, first, end, "attn_output", next_layer);
        if (full_start >= 0 && full_end >= full_start) {
            struct ggml_metal_node_range full = {
                .first = full_start,
                .end = full_end + 1,
                .found = true,
                .group = GGML_METAL_PROFILE_GROUP_FULL,
            };
            const int v_projection = find_named_layer_node(gf, first, end, "Vcur", next_layer);
            const int k_projection = find_named_layer_node(gf, first, end, "Kcur", next_layer);
            if (gf->nodes[full_start]->op == GGML_OP_MUL_MAT &&
                    v_projection > full_start && k_projection > v_projection &&
                    gf->nodes[v_projection]->op == GGML_OP_MUL_MAT &&
                    gf->nodes[k_projection]->op == GGML_OP_MUL_MAT) {
                add_profile_range(ranges, count, full_start, k_projection + 1,
                        GGML_METAL_PROFILE_GROUP_QKV);
            }
            if (gf->nodes[full_end]->op == GGML_OP_MUL_MAT) {
                add_profile_range(ranges, count, full_end, full_end + 1,
                        GGML_METAL_PROFILE_GROUP_PROJECTION);
            }
            for (int i = full.first; i < full.end; ++i) {
                const struct ggml_tensor * t = gf->nodes[i];
                if (t->op == GGML_OP_RMS_NORM && i + 1 < full.end &&
                        gf->nodes[i + 1]->op == GGML_OP_MUL && gf->nodes[i + 1]->src[0] == t &&
                        profile_node_references(gf->nodes[i + 1], "_norm.weight")) {
                    add_profile_range(ranges, count, i, i + 2, GGML_METAL_PROFILE_GROUP_NORM);
                }
            }
            add_profile_range(ranges, count, full.first, full.end, full.group);
        }

        // Only the next layer's named router-logit projection is tagged gate;
        // softmax, top-k, and neighboring bookkeeping remain unresolved.
        const int gate = find_named_layer_node(gf, first, end, "ffn_moe_logits", next_layer);
        add_profile_range(ranges, count, gate, gate + 1, GGML_METAL_PROFILE_GROUP_GATE);

        // Add the broad linear category last so recognized subspans win.
        add_profile_range(ranges, count, linear.first, linear.end, linear.group);
    }

    const int result_norm = find_named_node(gf, first, end, "result_norm");
    const int result_output = find_named_node(gf, first, end, "result_output");
    if (result_norm >= 0) {
        int head_start = result_norm;
        for (int i = first; i < result_norm; ++i) {
            if (gf->nodes[i]->op == GGML_OP_RMS_NORM) head_start = i;
        }
        add_profile_range(ranges, count, head_start, result_norm + 1, GGML_METAL_PROFILE_GROUP_HC);
    }
    add_profile_range(ranges, count, result_output, result_output + 1, GGML_METAL_PROFILE_GROUP_VOCAB);
}

static bool is_qwen4_shared_weight(const struct ggml_tensor * t, int32_t layer) {
    char layer_prefix[32];
    snprintf(layer_prefix, sizeof(layer_prefix), "blk.%d.", layer);
    const char * name = strstr(t->name, layer_prefix);
    if (!name) return false;
    name += strlen(layer_prefix);
    return strstr(name, "ffn_up_shexp") || strstr(name, "ffn_gate_shexp") ||
           strstr(name, "ffn_down_shexp") || strstr(name, "ffn_gate_inp_shexp");
}

static struct ggml_metal_node_range find_shared_range(struct ggml_cgraph * gf,
        int first, int end, int32_t layer) {
    struct ggml_metal_node_range range = { .first = end, .end = end, .found = false };
    if (layer < 0) return range;
    const int gated = find_named_layer_node(gf, first, end, "ffn_shexp_gated", layer);
    if (gated < 0) return range;
    for (int i = first; i <= gated; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] && is_qwen4_shared_weight(t->src[s], layer)) {
                range.first = i;
                range.end = gated + 1;
                range.found = true;
                return range;
            }
        }
    }
    return range;
}

static enum ggml_metal_profile_group profile_group_for_node(int i,
        struct ggml_metal_node_range shared,
        struct ggml_metal_node_range resident,
        struct ggml_metal_node_range missing,
        struct ggml_metal_node_range aggregate,
        const struct ggml_metal_node_range * extra_ranges, size_t n_extra_ranges,
        struct ggml_metal_node_range tail) {
    if (shared.found && i >= shared.first && i < shared.end) return GGML_METAL_PROFILE_GROUP_SHARED;
    if (resident.found && i >= resident.first && i < resident.end) return GGML_METAL_PROFILE_GROUP_RESIDENT;
    if (missing.found && i >= missing.first && i < missing.end) return GGML_METAL_PROFILE_GROUP_MISSING;
    if (aggregate.found && i >= aggregate.first && i < aggregate.end) return GGML_METAL_PROFILE_GROUP_AGGREGATE;
    for (size_t r = 0; r < n_extra_ranges; ++r) {
        const struct ggml_metal_node_range range = extra_ranges[r];
        if (range.found && i >= range.first && i < range.end) return range.group;
    }
    if (tail.found && i >= tail.first && i < tail.end) return tail.group;
    return GGML_METAL_PROFILE_GROUP_OTHER;
}

static id<MTLCommandBuffer> encode_profile_segment(ggml_metal_t ctx,
        struct ggml_cgraph * gf, int first, int end, size_t offset,
        bool mapped_wait, void * ticket, uint64_t ticket_value, bool ahead) {
    if (first >= end) return nil;
    bool has_work = false;
    for (int i = first; i < end; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        if (ggml_is_empty(t) || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
        if (t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
                t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE) continue;
        has_work = true;
        break;
    }
    // Avoid diagnostic command buffers for graph views and other no-op nodes.
    if (!has_work) return nil;
    id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
    id<MTLCommandBuffer> cmd = [queue commandBufferWithUnretainedReferences];
    if (mapped_wait) {
        [cmd encodeWaitForEvent:ctx->mapped value:ctx->router_value];
    }
    if (ticket) les_io_encode_wait(ticket, ticket_value + ahead, cmd);
    encode_ops(ctx, gf, first, end, cmd, offset);
    return cmd;
}

static id<MTLCommandBuffer> submit_profile_segment(ggml_metal_t ctx,
        id<MTLCommandBuffer> cmd, uint64_t cycle, int32_t layer,
        enum ggml_metal_profile_group group) {
    if (!cmd) return nil;
    [cmd commit];
    [ctx->cmd_bufs_ext addObject:[cmd retain]];
    ggml_metal_profile_track_command_buffer_group(ctx, cmd, cycle, layer, group);
    return cmd;
}

static id<MTLCommandBuffer> emit_profile_nodes(ggml_metal_t ctx,
        struct ggml_cgraph * gf, int first, int end, size_t offset,
        bool * mapped_wait_pending,
        struct ggml_metal_node_range shared,
        struct ggml_metal_node_range resident,
        struct ggml_metal_node_range missing,
        struct ggml_metal_node_range aggregate,
        struct ggml_metal_node_range tail,
        const struct ggml_metal_node_range * extra_ranges, size_t n_extra_ranges,
        uint64_t cycle, int32_t layer) {
    id<MTLCommandBuffer> last = nil;
    int i = first;
    while (i < end) {
        const enum ggml_metal_profile_group group = profile_group_for_node(i, shared,
                resident, missing, aggregate, extra_ranges, n_extra_ranges, tail);
        int next = i + 1;
        while (next < end && profile_group_for_node(next, shared, resident, missing,
                aggregate, extra_ranges, n_extra_ranges, tail) == group) ++next;
        id<MTLCommandBuffer> cmd = encode_profile_segment(ctx, gf, i, next, offset,
                *mapped_wait_pending, NULL, 0, false);
        if (cmd) {
            *mapped_wait_pending = false;
            last = submit_profile_segment(ctx, cmd, cycle, layer, group);
        }
        i = next;
    }
    return last;
}

// Prepare the shared and resident work while the previous router runs.
// Only the small ID mapping needs the router result on the CPU.
static enum ggml_status decode_layers(ggml_metal_t ctx, struct ggml_cgraph * gf, int map) {
    @autoreleasepool {
        // Harvest only buffers that have already completed; this never waits.
        ggml_metal_profile_harvest_completed(ctx);
        ctx->decode_rows = gf->nodes[map]->ne[1];
        if (!ctx->router) {
            id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
            ctx->router = [device newBufferWithLength:3*QWEN4_ROUTER_BYTES options:MTLResourceStorageModeShared];
            if (ctx->router) ctx->mapped = [device newSharedEvent];
        }
        if (!ctx->router || !ctx->mapped) {
            GGML_LOG_ERROR("%s: failed to allocate router synchronization resources\n", __func__);
            return GGML_STATUS_ALLOC_FAILED;
        }
        const char * name = "kernel_qwen4_publish";
        struct ggml_metal_pipeline_with_params pub = ggml_metal_library_get_pipeline(ctx->lib, name);
        if (!pub.pipeline) pub = ggml_metal_library_compile_pipeline(ctx->lib, name, name, NULL);
        if (!pub.pipeline) return GGML_STATUS_FAILED;
        const char * op_profile_env = getenv("LLAMA_MOE_METAL_OP_PROFILE");
        const bool op_profile_requested = op_profile_env && strcmp(op_profile_env, "1") == 0;
        const uint64_t head_cycle = ggml_expert_io_profile_current_cycle();
        const bool use_op_profile = op_profile_requested && head_cycle != 0;
        id<MTLCommandBuffer> prev = use_op_profile ?
            encode_profile_segment(ctx, gf, 0, map, QWEN4_ROUTER_BYTES, false, NULL, 0, false) :
            encode_range(ctx, gf, 0, map, false);
        if (use_op_profile && prev) {
            prev = submit_profile_segment(ctx, prev, head_cycle, -1, GGML_METAL_PROFILE_GROUP_OTHER);
        }
        uint64_t pending_cycle = 0;
        int32_t pending_layer = -1;
        while (map < gf->n_nodes) {
            struct ggml_tensor * t = gf->nodes[map];
            struct ggml_tensor * src = t->src[0];
            struct ggml_tensor * pred = t->op == GGML_OP_MAP_CUSTOM2 ? t->src[1] : NULL;
            uint32_t n = ggml_nelements(src);
            uint32_t count = n + (pred ? ggml_nelements(pred) : 0);
            GGML_ASSERT(count <= QWEN4_ROUTER_WORDS && ggml_nbytes(t) <= QWEN4_ROUTER_BYTES);
            const int end = next_decode_map(gf, map + 1);
            const int split = next_missing(gf, map + 1, end);
            const uint64_t profile_cycle = ggml_expert_io_profile_current_cycle();
            const bool profile_active = profile_cycle != 0;
            const bool op_profile_active = use_op_profile;
            const int32_t profile_layer = (profile_active || op_profile_active) ? decode_layer_id(gf, map + 1, end) : -1;
            // These are host-side encode and router-map elapsed proxies; do not wait for GPU timestamps.
            ggml_expert_io_metrics profile_delta = {0};
            const int32_t * table = NULL;
            if (t->op_params[8] == GGML_QWEN4_HITS && split < end) {
                memcpy(&table, t->op_params + 9, sizeof(table));
            }
            // One atomic word per ID. The generation and ID are observed together,
            // so the host never reads the router's temporary graph buffers.
            uint32_t args[2] = { n, (uint32_t)(++ctx->router_value << 8) };
            struct ggml_metal_buffer_id mailbox = {ctx->router, 0};
            id<MTLCommandBuffer> route_cmd = prev;
            if (op_profile_active) {
                id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
                route_cmd = [queue commandBufferWithUnretainedReferences];
            }
            ggml_metal_encoder_t enc = ggml_metal_encoder_init(route_cmd, false);
            ggml_metal_encoder_set_pipeline(enc, pub);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(src), 0);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(pred ? pred : src), 1);
            ggml_metal_encoder_set_buffer(enc, mailbox, 2);
            ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 3);
            int32_t none = -1;
            ggml_metal_encoder_set_bytes(enc, table ? table : &none, table ? 256*sizeof(int32_t) : sizeof(none), 4);
            uint32_t hits = table != NULL;
            ggml_metal_encoder_set_bytes(enc, &hits, sizeof(hits), 5);
            ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, count, 1, 1);
            ggml_metal_encoder_end_encoding(enc);
            ggml_metal_encoder_free(enc);
            if (op_profile_active) {
                route_cmd = submit_profile_segment(ctx, route_cmd, profile_cycle, profile_layer,
                        GGML_METAL_PROFILE_GROUP_ROUTER);
            } else {
                // The incoming buffer is the preceding layer's late segment. It is
                // combined with this layer's router and, when table-backed, resident work.
                if (pending_cycle != 0) {
                    if (pending_cycle == profile_cycle) {
                        ggml_metal_profile_track_command_buffer(ctx, prev, pending_cycle, pending_layer);
                    }
                } else if (profile_cycle != 0) {
                    // This head buffer also contains the graph prefix, so retain its
                    // timing in cycle totals without attributing it to a layer.
                    ggml_metal_profile_track_command_buffer(ctx, prev, profile_cycle, -1);
                }
            }
            if (table && !op_profile_active) {
                const int64_t encode_start = profile_active ? ggml_time_us() : 0;
                encode_ops(ctx, gf, map + 1, split, prev, 2*QWEN4_ROUTER_BYTES);
                if (profile_active) profile_delta.resident_encode_us += (uint64_t) (ggml_time_us() - encode_start);
            }
            if (!op_profile_active) {
                [prev commit];
                [ctx->cmd_bufs_ext addObject:[prev retain]];
            }
            id<MTLCommandBuffer> ready = op_profile_active ? route_cmd : prev;
            struct ggml_metal_node_range resident_range = { .first = end, .end = end, .found = false };
            struct ggml_metal_node_range missing_range = { .first = end, .end = end, .found = false };
            struct ggml_metal_node_range shared_range = { .first = end, .end = end, .found = false };
            struct ggml_metal_node_range aggregate_range = { .first = end, .end = end, .found = false };
            struct ggml_metal_node_range tail_range = { .first = end, .end = end, .found = false };
            struct ggml_metal_node_range extra_ranges[GGML_METAL_MAX_EXTRA_PROFILE_RANGES] = {0};
            size_t n_extra_ranges = 0;
            if (op_profile_active) {
                resident_range = find_phase_range(gf, map + 1, end, GGML_MOE_PHASE_RESIDENT);
                missing_range = find_phase_range(gf, map + 1, end, GGML_MOE_PHASE_MISSING);
                shared_range = find_shared_range(gf, map + 1, end, profile_layer);
                if (shared_range.found && resident_range.found &&
                        shared_range.first < resident_range.end && resident_range.first < shared_range.end) {
                    shared_range.found = false;
                }
                const int aggregate_start = missing_range.found ? missing_range.end :
                    (resident_range.found ? resident_range.end : map + 1);
                const int ffn_out = find_named_layer_node(gf, map + 1, end, "ffn_out", profile_layer);
                const int aggregate_root = ffn_out >= 0 ? ffn_out :
                    find_named_layer_node(gf, map + 1, end, "ffn_moe_out", profile_layer);
                aggregate_range = (struct ggml_metal_node_range) {
                    .first = aggregate_start,
                    .end = aggregate_root >= aggregate_start ? aggregate_root + 1 : aggregate_start,
                    .found = aggregate_root >= aggregate_start,
                };
                const int aggregate_end = aggregate_range.end;
                const int output_root = end == gf->n_nodes ? find_named_node(gf, map + 1, end, "result_output") : -1;
                tail_range = (struct ggml_metal_node_range) {
                    .first = aggregate_end,
                    .end = end < gf->n_nodes ? end : (output_root >= aggregate_end ? output_root + 1 : aggregate_end),
                    .found = aggregate_range.found && aggregate_end < end && (end < gf->n_nodes || output_root >= aggregate_end),
                    .group = end < gf->n_nodes ? GGML_METAL_PROFILE_GROUP_ATTENTION : GGML_METAL_PROFILE_GROUP_OUTPUT,
                };
                if (tail_range.found) {
                    add_qwen4_profile_ranges(gf, tail_range.first, tail_range.end,
                            profile_layer, extra_ranges, &n_extra_ranges);
                }
            }
            bool mapped_wait_pending = !table;
            if (op_profile_active) {
                const int64_t encode_start = profile_active ? ggml_time_us() : 0;
                ready = emit_profile_nodes(ctx, gf, map + 1, split,
                        table ? 2*QWEN4_ROUTER_BYTES : QWEN4_ROUTER_BYTES,
                        &mapped_wait_pending, shared_range, resident_range, missing_range,
                        aggregate_range, tail_range, extra_ranges, n_extra_ranges,
                        profile_cycle, profile_layer);
                if (!ready) ready = route_cmd;
                if (profile_active) profile_delta.resident_encode_us += (uint64_t) (ggml_time_us() - encode_start);
            } else if (!table) {
                const int64_t encode_start = profile_active ? ggml_time_us() : 0;
                ready = encode_range(ctx, gf, map + 1, split, false);
                if (profile_active) profile_delta.resident_encode_us += (uint64_t) (ggml_time_us() - encode_start);
                [ready commit];
                ggml_metal_profile_track_command_buffer(ctx, ready, profile_cycle, profile_layer);
                [ctx->cmd_bufs_ext addObject:[ready retain]];
            }
            uint64_t epoch = 0;
            void * data = split < end ? gf->nodes[split]->src[0]->data : NULL;
            void * ticket = les_io_lookup(data, &epoch);
            // A demand read advances its layer's event once. On an all-hit
            // layer we signal that same value ourselves after mapping the IDs.
            const int64_t missing_encode_start = profile_active && ticket ? ggml_time_us() : 0;
            id<MTLCommandBuffer> late = nil;
            if (op_profile_active) {
                if (ticket && missing_range.found) {
                    late = encode_profile_segment(ctx, gf, missing_range.first, missing_range.end,
                            QWEN4_ROUTER_BYTES, mapped_wait_pending, ticket, epoch, true);
                    if (late) mapped_wait_pending = false;
                }
            } else if (ticket) {
                late = encode_range(ctx, gf, split, end, true);
            }
            if (profile_active && ticket) {
                profile_delta.missing_encode_us += (uint64_t) (ggml_time_us() - missing_encode_start);
            }
            const int64_t start = ggml_time_us();
            int32_t ids[QWEN4_ROUTER_WORDS];
            uint32_t * words = ctx->router.contents;
            struct ggml_tensor slots = *t;
            // A standalone router graph returns its map as a regular tensor.
            // In split decode, both expert phases read the shared slot list.
            if (split < end) {
                slots.buffer = NULL;
                slots.data = words + QWEN4_ROUTER_WORDS;
            }
            for (int j = 0; j < (int) count;) {
                uint32_t word = __atomic_load_n(words + j, __ATOMIC_ACQUIRE);
                if ((word & ~255u) == args[1]) {
                    ids[j++] = word & 255;
                    continue;
                }
                if (ggml_time_us() - start > 3000) {
                    [route_cmd waitUntilCompleted];
                    if (route_cmd.status != MTLCommandBufferStatusCompleted ||
                            (__atomic_load_n(words + j, __ATOMIC_ACQUIRE) & ~255u) != args[1]) {
                        GGML_LOG_ERROR("%s: failed to read router IDs, Metal status %d\n", __func__, (int) route_cmd.status);
                        memset(slots.data, 0, ggml_nbytes(t));
                        ctx->mapped.signaledValue = ctx->router_value;
                        ctx->cmd_buf_last = ready;
                        ctx->has_error = true;
                        if (profile_active) profile_decode_layer(profile_cycle, profile_layer, &profile_delta);
                        return GGML_STATUS_FAILED;
                    }
                }
            }
            if (profile_active) {
                // CPU elapsed in the existing router ID polling loop, including
                // the fallback GPU wait and host visibility checks.
                profile_delta.router_wait_us += (uint64_t) (ggml_time_us() - start);
            }
            struct ggml_tensor input = *src;
            input.buffer = NULL;
            input.data = ids;
            const int64_t mapping_start = profile_active ? ggml_time_us() : 0;
            if (t->op == GGML_OP_MAP_CUSTOM1) {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, t->op_params, sizeof(p));
                p.fun(&slots, &input, 0, 1, p.userdata);
            } else {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, t->op_params, sizeof(p));
                struct ggml_tensor prediction = *pred;
                prediction.buffer = NULL;
                prediction.data = ids + n;
                p.fun(&slots, &input, &prediction, 0, 1, p.userdata);
            }
            if (profile_active) {
                profile_delta.slot_mapping_us += (uint64_t) (ggml_time_us() - mapping_start);
                profile_delta.slot_mapping_calls++;
            }
            if (!table) ctx->mapped.signaledValue = ctx->router_value;
            if (ticket) {
                uint64_t next;
                les_io_lookup(data, &next);
                if (epoch == next) les_io_signal(ticket, les_io_begin(ticket));
            }
            if (op_profile_active) {
                id<MTLCommandBuffer> last = ready;
                if (missing_range.found) {
                    if (!late) {
                        uint64_t late_epoch = 0;
                        void * late_ticket = les_io_lookup(data, &late_epoch);
                        late = encode_profile_segment(ctx, gf, missing_range.first, missing_range.end,
                                QWEN4_ROUTER_BYTES, mapped_wait_pending, late_ticket, late_epoch, false);
                        if (late) mapped_wait_pending = false;
                    }
                    if (late) {
                        last = submit_profile_segment(ctx, late, profile_cycle, profile_layer,
                                GGML_METAL_PROFILE_GROUP_MISSING);
                    }
                    const int64_t encode_start = profile_active ? ggml_time_us() : 0;
                    id<MTLCommandBuffer> tail = emit_profile_nodes(ctx, gf, missing_range.end, end,
                            QWEN4_ROUTER_BYTES, &mapped_wait_pending, shared_range, resident_range,
                            missing_range, aggregate_range, tail_range, extra_ranges,
                            n_extra_ranges, profile_cycle, profile_layer);
                    if (tail) last = tail;
                    if (profile_active) profile_delta.missing_encode_us += (uint64_t) (ggml_time_us() - encode_start);
                }
                prev = last;
            } else if (late) {
                prev = late;
            } else {
                const int64_t encode_start = profile_active ? ggml_time_us() : 0;
                prev = encode_range(ctx, gf, split, end, false);
                if (profile_active) profile_delta.missing_encode_us += (uint64_t) (ggml_time_us() - encode_start);
            }
            if (profile_active) profile_decode_layer(profile_cycle, profile_layer, &profile_delta);
            pending_cycle = profile_cycle;
            pending_layer = profile_layer;
            ggml_metal_profile_harvest_completed(ctx);
            map = end;
        }
        // This buffer contains the final late range, with no following map to add.
        if (!use_op_profile) {
            if (pending_cycle != 0) {
                ggml_metal_profile_track_command_buffer(ctx, prev, pending_cycle, pending_layer);
            }
            [prev commit];
            [ctx->cmd_bufs_ext addObject:[prev retain]];
        }
        ctx->cmd_buf_last = prev;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    // number of nodes encoded by the main thread (empirically determined)

    int n_main = MAX(64, 0.1*gf->n_nodes);
    // Keep the shared-expert prefix in a command buffer without an I/O dependency.
    bool ready_prefix = false;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (strstr(gf->nodes[i]->name, "ffn_shexp") != NULL) ready_prefix = true;
        if (gf->nodes[i]->op == GGML_OP_MUL_MAT_ID && gf->nodes[i]->op_params[GGML_MOE_PHASE_PARAM] != GGML_MOE_PHASE_RESIDENT) {
            if (ready_prefix && i > 0) n_main = i;
            break;
        }
    }

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    const int map = next_decode_map(gf, 0);
    if (map < gf->n_nodes) return decode_layers(ctx, gf, map);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_nodes_0 are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    @autoreleasepool {
        ctx->gf = gf;

        ctx->n_nodes_0 = MIN(n_main, gf->n_nodes);
        ctx->n_nodes_1 = gf->n_nodes - ctx->n_nodes_0;

        ctx->n_nodes_per_cb = (ctx->n_nodes_1 + ctx->n_cb - 1) / ctx->n_cb;

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            ctx->capture_compute = -1;

            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                if (![[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error]) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s'\n", __func__, [[error localizedDescription] UTF8String]);
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // the main thread commits the first few commands immediately
        // cmd_buf[n_cb]
        {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[n_cb].obj) {
                [ctx->cmd_bufs[n_cb].obj release];
            }
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            [cmd_buf enqueue];

            ctx->encode_async(n_cb);
        }

        // remember the command buffer for the next iteration
        ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

        // prepare the rest of the command buffers asynchronously (optional)
        // cmd_buf[0.. n_cb)
        for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[cb_idx].obj) {
                [ctx->cmd_bufs[cb_idx].obj release];
            }
            ctx->cmd_bufs[cb_idx].obj = cmd_buf;

            // always enqueue the first two command buffers
            // enqueue all of the command buffers if we don't need to abort
            if (cb_idx < 2 || ctx->abort_callback == NULL) {
                [cmd_buf enqueue];

                // update the pointer to the last queued command buffer
                // this is needed to implement synchronize()
                ctx->cmd_buf_last = cmd_buf;
            }
        }

        dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    return GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    return GGML_STATUS_FAILED;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    return GGML_STATUS_ABORTED;
                }

                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            ctx->capture_started = false;
        }
    }

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    // The CPU writes these IDs before the preceding command buffer retires.
    // Keep them out of GPU scratch for the entire graph, even without reordering.
    for (int i = next_decode_map(gf, 0); i < gf->n_nodes; i = next_decode_map(gf, i + 1)) {
        ggml_set_input(gf->nodes[i]);
        ggml_set_output(gf->nodes[i]);
    }

    if (ctx->use_graph_optimize) {

        int map = next_decode_map(gf, 0);
        if (map < gf->n_nodes) {
            struct ggml_cgraph head = ggml_graph_view(gf, 0, map);
            ggml_graph_optimize(&head);
            while (map < gf->n_nodes) {
                const int end = next_decode_map(gf, map + 1);
                const int split = next_missing(gf, map + 1, end);
                struct ggml_cgraph ready = ggml_graph_view(gf, map + 1, split);
                struct ggml_cgraph late = ggml_graph_view(gf, split, end);
                ggml_graph_optimize(&ready);
                ggml_graph_optimize(&late);
                map = end;
            }
            return;
        }

        // Readiness is an external dependency: the generic memory-only reorder
        // cannot move late kernels into the ready prefix's command buffer.
        int boundary = -1;
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i]->op == GGML_OP_MUL_MAT_ID && gf->nodes[i]->op_params[GGML_MOE_PHASE_PARAM] == GGML_MOE_PHASE_MISSING) {
                boundary = i;
                break;
            }
        }
        if (boundary > 0) {
            struct ggml_cgraph ready = ggml_graph_view(gf, 0, boundary);
            struct ggml_cgraph late = ggml_graph_view(gf, boundary, gf->n_nodes);
            ggml_graph_optimize(&ready);
            ggml_graph_optimize(&late);
        } else {
            ggml_graph_optimize(gf);
        }
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        const int n_nodes_0 = ctx->n_nodes_0;
        const int n_nodes_1 = ctx->n_nodes_1;

        const int n_nodes_per_cb = ctx->n_nodes_per_cb;

        int idx_start = 0;
        int idx_end   = n_nodes_0;

        if (cb_idx < n_cb_l) {
            idx_start = n_nodes_0 + (                                         (cb_idx + 0) * n_nodes_per_cb);
            idx_end   = n_nodes_0 + (MIN((cb_idx == n_cb_l - 1) ? n_nodes_1 : (cb_idx + 1) * n_nodes_per_cb, n_nodes_1));
        }

        id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;


        // Queue a GPU-side dependency before creating the compute encoder.
        // Host encoding and later independent work can proceed immediately.
        void * previous = NULL;
        for (int i = idx_start; i < idx_end; ++i) {
            const struct ggml_tensor * op = ctx->gf->nodes[i];
            if (op->op == GGML_OP_MUL_MAT_ID && op->op_params[GGML_MOE_PHASE_PARAM] != GGML_MOE_PHASE_RESIDENT) {
                uint64_t value = 0;
                void * ticket = les_io_lookup(op->src[0]->data, &value);
                if (ticket && ticket != previous) {
                    les_io_encode_wait(ticket, value, cmd_buf);
                    previous = ticket;
                }
            }
        }

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            idx_start,
            idx_end,
            ctx->use_fusion,
            ctx->use_concurrency,
            ctx->capture_compute,
            ctx->debug_graph,
            ctx->debug_fusion);

        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }

            idx += res - 1;
        }

        ggml_metal_op_free(ctx_op);

        if (cb_idx < 2 || ctx->abort_callback == NULL) {
            [cmd_buf commit];
        }
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
