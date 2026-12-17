#ifndef LOGGER_H
#define LOGGER_H

#include <string>
#include <cstdarg>

namespace ocr {

enum class LogLevel {
    TRACE = 0,
    DEBUG = 1,
    INFO = 2,
    WARN = 3,
    ERROR = 4,
    OFF = 5,
};

using LogCallback = void ( * )( int level, const char *tag, const char *msg );

void set_log_level( LogLevel level );
LogLevel get_log_level();

void set_log_callback( LogCallback cb );
LogCallback get_log_callback();

void log_impl( LogLevel level, const char *tag, const char *fmt, ... );

} // namespace ocr

#define OCR_LOG_TRACE( tag, ... ) ::ocr::log_impl( ::ocr::LogLevel::TRACE, tag, __VA_ARGS__ )
#define OCR_LOG_DEBUG( tag, ... ) ::ocr::log_impl( ::ocr::LogLevel::DEBUG, tag, __VA_ARGS__ )
#define OCR_LOG_INFO( tag, ... ) ::ocr::log_impl( ::ocr::LogLevel::INFO, tag, __VA_ARGS__ )
#define OCR_LOG_WARN( tag, ... ) ::ocr::log_impl( ::ocr::LogLevel::WARN, tag, __VA_ARGS__ )
#define OCR_LOG_ERROR( tag, ... ) ::ocr::log_impl( ::ocr::LogLevel::ERROR, tag, __VA_ARGS__ )

#endif /* LOGGER_H */