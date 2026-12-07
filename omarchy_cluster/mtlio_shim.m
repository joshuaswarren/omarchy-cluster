// Metal fast resource loading (MTLIO) for omarchy_cluster.mtlio: plain C entry points ctypes can call.
// Built on first use with the Command Line Tools' clang; every object is returned retained (CFBridgingRetain) and
// freed by mtlio_release.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef struct {
    void *device;  // id<MTLDevice>
    void *queue;   // id<MTLIOCommandQueue>
} mtlio_ctx;

static void fail(char *err, size_t cap, NSString *what, NSError *e) {
    if (!err || !cap)
        return;
    NSString *msg = e ? [NSString stringWithFormat:@"%@: %@", what, e.localizedDescription] : what;
    strlcpy(err, msg.UTF8String, cap);
}

int mtlio_open(mtlio_ctx *ctx, char *err, size_t cap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fail(err, cap, @"no Metal device", nil);
            return -1;
        }
        MTLIOCommandQueueDescriptor *d = [MTLIOCommandQueueDescriptor new];
        d.type = MTLIOCommandQueueTypeConcurrent;
        d.priority = MTLIOPriorityHigh;
        NSError *e = nil;
        id<MTLIOCommandQueue> q = [dev newIOCommandQueueWithDescriptor:d error:&e];
        if (!q) {
            fail(err, cap, @"newIOCommandQueueWithDescriptor", e);
            return -1;
        }
        ctx->device = (void *)CFBridgingRetain(dev);
        ctx->queue = (void *)CFBridgingRetain(q);
        return 0;
    }
}

void *mtlio_file(mtlio_ctx *ctx, const char *path, char *err, size_t cap) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        NSError *e = nil;
        id<MTLIOFileHandle> h = [dev newIOFileHandleWithURL:url error:&e];
        if (!h) {
            fail(err, cap, @"newIOFileHandleWithURL", e);
            return NULL;
        }
        return (void *)CFBridgingRetain(h);
    }
}

// A shared-storage buffer: the CPU reads its bytes at *contents, and the GPU could bind it without a copy.
void *mtlio_buffer(mtlio_ctx *ctx, size_t size, void **contents) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLBuffer> b = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b)
            return NULL;
        *contents = b.contents;
        return (void *)CFBridgingRetain(b);
    }
}

// One command buffer loading `size` bytes at `file_offset` of `file` into the start of `buffer`; committed on return.
void *mtlio_load(mtlio_ctx *ctx, void *file, void *buffer, size_t size, size_t file_offset) {
    @autoreleasepool {
        id<MTLIOCommandQueue> q = (__bridge id<MTLIOCommandQueue>)ctx->queue;
        id<MTLIOCommandBuffer> cb = [q commandBuffer];
        [cb loadBuffer:(__bridge id<MTLBuffer>)buffer
                         offset:0
                           size:size
                   sourceHandle:(__bridge id<MTLIOFileHandle>)file
             sourceHandleOffset:file_offset];
        [cb commit];
        return (void *)CFBridgingRetain(cb);
    }
}

// Waits for one command buffer. 0 = complete, else the MTLIOStatus value; `err` names the error if any.
int mtlio_wait(void *command_buffer, char *err, size_t cap) {
    @autoreleasepool {
        id<MTLIOCommandBuffer> cb = (__bridge id<MTLIOCommandBuffer>)command_buffer;
        [cb waitUntilCompleted];
        if (cb.status == MTLIOStatusComplete)
            return 0;
        fail(err, cap, @"MTLIO load failed", cb.error);
        return (int)cb.status;
    }
}

// Non-blocking: 1 when the command buffer has finished (any status), 0 while it runs.
int mtlio_done(void *command_buffer) {
    id<MTLIOCommandBuffer> cb = (__bridge id<MTLIOCommandBuffer>)command_buffer;
    return cb.status != MTLIOStatusPending;
}

void mtlio_release(void *object) {
    if (object)
        CFRelease(object);
}
