#include "logger.h"

#include <cstdio>
#include <cstring>
#include <mutex>

namespace ocr {

static LogLevel g_log_level = LogLevel::WARN;
static LogCallback g_log_callback = nullptr;
static std::mutex g_log_mutex;

void set_log_level( LogLevel level ) {
    std::lock_guard<std::mutex> lock( g_log_mutex );
    g_log_level = level;
}

LogLevel get_log_level() {
    std::lock_guard<std::mutex> lock( g_log_mutex );
    return g_log_level;
}

void set_log_callback( LogCallback cb ) {
    std::lock_guard<std::mutex> lock( g_log_mutex );
    g_log_callback = cb;
}

LogCallback get_log_callback() {
    std::lock_guard<std::mutex> lock( g_log_mutex );
    return g_log_callback;
}

void log_impl( LogLevel level, const char *tag, const char *fmt, ... ) {
    if ( level < g_log_level )
        return;
    LogCallback cb = g_log_callback;
    if ( !cb )
        return;
    char buf[2048];
    va_list args;
    va_start( args, fmt );
    vsnprintf( buf, sizeof( buf ), fmt, args );
    va_end( args );

    cb( static_cast<int>( level ), tag ? tag : "", buf );
}

} // namespace ocr