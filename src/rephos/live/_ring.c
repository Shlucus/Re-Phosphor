/* Where a HackRF's library leaves its samples. It calls back from a thread of its own every few
 * milliseconds and loses signal when it has to wait, so nothing here waits for Python: CALLBACK is
 * plain C, and take() sleeps without Python's lock. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <pythread.h>
#include <stdint.h>
#include <string.h>

typedef Py_ssize_t N;

typedef struct {
    PyObject_HEAD
    uint8_t *data;
    N size, first, held;        /* the samples: `held` bytes from `first` on, around the end */
    N dropped;                  /* bytes thrown away before those */
    N lost;                     /* ... and before the ones that take() gave last */
    PyThread_type_lock guard;   /* of all the above */
    PyThread_type_lock news;    /* free: something came since take() looked last */
} Ring;

/* hackrf_transfer of hackrf.h, the same in every version of the library */
typedef struct {
    void *device;
    uint8_t *buffer;
    int buffer_length, valid_length;
    void *rx_ctx, *tx_ctx;
} Transfer;

/* signed to unsigned, as every other radio sends them: turn the top bit */
static void unsign(uint8_t *to, const uint8_t *from, N n) {
    N i;
    for (i = 0; i < n; i++) to[i] = from[i] ^ 0x80;
}

static int callback(Transfer *t) {
    Ring *r = t->rx_ctx;
    N n = t->valid_length, end, part;
    if (n <= 0 || n > r->size) return 0;
    PyThread_acquire_lock(r->guard, WAIT_LOCK);
    if (n > r->size - r->held) {            /* nobody came for half a second: start afresh, in one
                                               piece, rather than with a hole in the middle */
        r->dropped += r->held;
        r->held = 0;
    }
    end = (r->first + r->held) % r->size;
    part = n < r->size - end ? n : r->size - end;
    unsign(r->data + end, t->buffer, part);
    unsign(r->data, t->buffer + part, n - part);
    r->held += n;
    PyThread_release_lock(r->guard);
    PyThread_acquire_lock(r->news, NOWAIT_LOCK);
    PyThread_release_lock(r->news);
    return 0;
}

static PyObject *take(Ring *r, PyObject *args) {
    N n, part;
    double wait_s;
    int there = 0;
    PyObject *out;
    if (!PyArg_ParseTuple(args, "nd", &n, &wait_s)) return NULL;
    if (n < 0 || n > r->size) return PyErr_Format(PyExc_ValueError, "0 to %zd bytes", r->size);
    if (!(out = PyBytes_FromStringAndSize(NULL, n))) return NULL;
    Py_BEGIN_ALLOW_THREADS
    for (;;) {
        PyThread_acquire_lock(r->guard, WAIT_LOCK);
        if ((there = r->held >= n)) break;
        PyThread_release_lock(r->guard);
        if (PyThread_acquire_lock_timed(r->news, (PY_TIMEOUT_T)(wait_s * 1e6), 0) != PY_LOCK_ACQUIRED)
            break;
    }
    if (there) {
        part = n < r->size - r->first ? n : r->size - r->first;
        memcpy(PyBytes_AS_STRING(out), r->data + r->first, part);
        memcpy(PyBytes_AS_STRING(out) + part, r->data, n - part);
        r->first = (r->first + n) % r->size;
        r->held -= n;
        r->lost = r->dropped;
        r->dropped = 0;
        PyThread_release_lock(r->guard);
    }
    Py_END_ALLOW_THREADS
    if (there) return out;
    Py_DECREF(out);
    return PyBytes_FromStringAndSize(NULL, 0);
}

static PyObject *clear(Ring *r, PyObject *none) {
    PyThread_acquire_lock(r->guard, WAIT_LOCK);
    r->held = r->dropped = r->lost = 0;
    PyThread_release_lock(r->guard);
    Py_RETURN_NONE;
}

static PyObject *get_held(Ring *r, void *none) {
    N held;
    PyThread_acquire_lock(r->guard, WAIT_LOCK);
    held = r->held;
    PyThread_release_lock(r->guard);
    return PyLong_FromSsize_t(held);
}

static PyObject *get_lost(Ring *r, void *none) { return PyLong_FromSsize_t(r->lost); }

static PyObject *get_address(Ring *r, void *none) { return PyLong_FromVoidPtr(r); }

static void dealloc(Ring *r) {
    PyMem_RawFree(r->data);
    if (r->guard) PyThread_free_lock(r->guard);
    if (r->news) PyThread_free_lock(r->news);
    Py_TYPE(r)->tp_free((PyObject *)r);
}

static PyObject *new_ring(PyTypeObject *type, PyObject *args, PyObject *kw) {
    N size;
    Ring *r;
    if (!PyArg_ParseTuple(args, "n", &size)) return NULL;
    if (size < 1) return PyErr_Format(PyExc_ValueError, "no room for anything");
    if (!(r = (Ring *)type->tp_alloc(type, 0))) return NULL;
    r->size = size;
    r->data = PyMem_RawMalloc(size);
    r->guard = PyThread_allocate_lock();
    r->news = PyThread_allocate_lock();
    if (!r->data || !r->guard || !r->news) {
        Py_DECREF(r);
        return PyErr_NoMemory();
    }
    return (PyObject *)r;
}

static PyMethodDef ring_methods[] = {
    {"take", (PyCFunction)take, METH_VARARGS,
     "take(n, wait_s): the next n bytes at once, b'' when nothing came for wait_s"},
    {"clear", (PyCFunction)clear, METH_NOARGS, "throw away what is waiting"},
    {NULL, NULL, 0, NULL}};
static PyGetSetDef ring_values[] = {
    {"held", (getter)get_held, NULL, "bytes that wait for take()", NULL},
    {"lost", (getter)get_lost, NULL, "bytes lost just before those that take() gave last", NULL},
    {"address", (getter)get_address, NULL, "for hackrf_start_rx, as its context", NULL},
    {NULL, NULL, NULL, NULL, NULL}};
static PyTypeObject ring_type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "rephos.live._ring.Ring", .tp_basicsize = sizeof(Ring), .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Ring(size)", .tp_new = new_ring, .tp_dealloc = (destructor)dealloc,
    .tp_methods = ring_methods, .tp_getset = ring_values};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_ring", NULL, -1, NULL};
PyMODINIT_FUNC PyInit__ring(void) {
    PyObject *m, *at;
    if (PyType_Ready(&ring_type) < 0 || !(m = PyModule_Create(&module))) return NULL;
    Py_INCREF(&ring_type);
    at = PyLong_FromVoidPtr((void *)callback);
    if (PyModule_AddObject(m, "Ring", (PyObject *)&ring_type) < 0 || !at
            || PyModule_AddObject(m, "CALLBACK", at) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
