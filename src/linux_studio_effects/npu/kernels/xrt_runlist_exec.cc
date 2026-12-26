#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string>
#include <typeinfo>
#include <xrt/experimental/xrt_kernel.h>

static const char *const _ABI_IDS[] = {
    "_gcc_libstdcpp_cxxabi1018",
    "system_libstdcpp_gxx_abi_1xxx_use_cxx11_abi_1",
    "system_libstdcpp_gxx_abi_1xxx_use_cxx11_abi_0",
};

static PyObject *runlist_exec_wait(PyObject * /*self*/, PyObject *py_rl) {
    PyObject *ti_cap = PyCapsule_New((void *)&typeid(xrt::runlist), typeid(std::type_info).name(), nullptr);
    if (!ti_cap) {
        return nullptr;
    }
    PyObject *meth = PyUnicode_FromString("_pybind11_conduit_v1_");
    PyObject *kind = PyBytes_FromString("raw_pointer_ephemeral");
    if (!meth || !kind) {
        Py_XDECREF(meth);
        Py_XDECREF(kind);
        Py_DECREF(ti_cap);
        return nullptr;
    }

    PyObject *ptr_cap = nullptr;
    for (const char *abi_id : _ABI_IDS) {
        PyObject *abi = PyBytes_FromString(abi_id);
        if (!abi) {
            Py_DECREF(meth);
            Py_DECREF(kind);
            Py_DECREF(ti_cap);
            return nullptr;
        }
        ptr_cap = PyObject_CallMethodObjArgs(py_rl, meth, abi, ti_cap, kind, nullptr);
        Py_DECREF(abi);
        if (!ptr_cap) {
            Py_DECREF(meth);
            Py_DECREF(kind);
            Py_DECREF(ti_cap);
            return nullptr;
        }
        if (ptr_cap != Py_None) {
            break;
        }
        Py_DECREF(ptr_cap);
        ptr_cap = nullptr;
    }
    Py_DECREF(meth);
    Py_DECREF(kind);
    Py_DECREF(ti_cap);

    if (!ptr_cap) {
        PyErr_SetString(PyExc_RuntimeError, "pybind11 conduit returned None for xrt::runlist");
        return nullptr;
    }

    void *raw = PyCapsule_GetPointer(ptr_cap, typeid(xrt::runlist).name());
    if (!raw) {
        Py_DECREF(ptr_cap);
        return nullptr;
    }

    auto *rl = static_cast<xrt::runlist *>(raw);
    std::string err;
    Py_BEGIN_ALLOW_THREADS
    try {
        rl->execute();
        rl->wait();
    } catch (const std::exception &e) {
        err = e.what();
    }
    Py_END_ALLOW_THREADS

    Py_DECREF(ptr_cap);
    if (!err.empty()) {
        PyErr_SetString(PyExc_RuntimeError, err.c_str());
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyMethodDef _METHODS[] = {
    {"runlist_exec_wait", runlist_exec_wait, METH_O, "Execute and wait on xrt::runlist without holding the Python GIL."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef _MODULE = {
    PyModuleDef_HEAD_INIT,
    "_xrt_runlist_exec",
    nullptr,
    -1,
    _METHODS,
};

PyMODINIT_FUNC PyInit__xrt_runlist_exec(void) {
    return PyModule_Create(&_MODULE);
}
