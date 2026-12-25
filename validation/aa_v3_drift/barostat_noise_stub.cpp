// error classes that the header needs for linking; never thrown here
#include "gromacs/utility/exceptions.h"
namespace gmx { namespace internal { IExceptionInfo::~IExceptionInfo() {} }
GromacsException::GromacsException(const ExceptionInitializer&) {}
void GromacsException::setInfo(const std::type_index&, internal::ExceptionInfoPointer&&) {}
const char* GromacsException::what() const noexcept { return "error"; }
int InternalError::errorCode() const { return 1; } }
