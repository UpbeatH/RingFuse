#include "p4.hpp"
// Fail closed on the two GPU-only S5r paths when linking CPU tests.
namespace direct {
void build(const char*,const char*,int,int){throw std::runtime_error("device build not enabled");}
void scan(const char*,const char*,const p4::Task&,int){throw std::runtime_error("device path not enabled");}
}
