/* The merge loop of powermap.segment_boxes in C: same order of merges, same ties, same result.
 * Optional: without a compiler the package installs without it and the Python loop runs. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double cost; int a, b, va, vb; } Edge;
typedef struct { Edge *at; size_t n, room; } Heap;
typedef struct { int *at, n, room; } List;

static int before(const Edge *p, const Edge *q) { /* the order of Python tuples */
    if (p->cost != q->cost) return p->cost < q->cost;
    if (p->a != q->a) return p->a < q->a;
    if (p->b != q->b) return p->b < q->b;
    if (p->va != q->va) return p->va < q->va;
    return p->vb < q->vb;
}

static int push(Heap *h, Edge e) {
    size_t i, up;
    if (h->n == h->room) {
        Edge *more = realloc(h->at, 2 * h->room * sizeof(Edge));
        if (!more) return -1;
        h->at = more;
        h->room *= 2;
    }
    for (i = h->n++; i; i = up) {
        up = (i - 1) / 2;
        if (!before(&e, &h->at[up])) break;
        h->at[i] = h->at[up];
    }
    h->at[i] = e;
    return 0;
}

static Edge pop(Heap *h) {
    Edge top = h->at[0], e = h->at[--h->n];
    size_t i = 0, c;
    while ((c = 2 * i + 1) < h->n) {
        if (c + 1 < h->n && before(&h->at[c + 1], &h->at[c])) c++;
        if (!before(&h->at[c], &e)) break;
        h->at[i] = h->at[c];
        i = c;
    }
    h->at[i] = e;
    return top;
}

static int find(int *parent, int i) {
    while (parent[i] != i) i = parent[i] = parent[parent[i]];
    return i;
}

static double distance(const double *x, int k, int a, int b) {
    double sum = 0, d;
    int i;
    for (i = 0; i < k; i++) {
        d = x[(size_t)a * k + i] - x[(size_t)b * k + i];
        sum += d * d;
    }
    return sum;
}

/* x: (rows * w, k) tile means, overwritten. root: (rows * w) the tile each tile ends up with. */
static int merge_tiles(double *x, int k, int rows, int w, double tile, double limit, int *root) {
    int n = rows * w, i, j, y, side, stamp = 0, bad = -1;
    Heap heap = {malloc((2 * (size_t)n + 1) * sizeof(Edge)), 0, 2 * (size_t)n + 1};
    double *size = malloc((n + 1) * sizeof(double));
    int *version = calloc(n + 1, sizeof(int)), *degree = calloc(n + 1, sizeof(int));
    int *mark = calloc(n + 1, sizeof(int)), *found = malloc((n + 1) * sizeof(int));
    List *near = calloc(n + 1, sizeof(List));
    if (!heap.at || !size || !version || !degree || !mark || !found || !near) goto done;
    for (i = 0; i < n; i++) {
        root[i] = i;
        size[i] = tile;
        near[i].room = 4;
        if (!(near[i].at = malloc(4 * sizeof(int)))) goto done;
    }
    for (y = 0, i = 0; y < rows; y++)
        for (j = 0; j < w; j++, i++)
            for (side = 0; side < 2; side++) {
                int b = side ? i + w : i + 1;
                Edge e = {0, i, b, 0, 0};
                if (side ? y + 1 == rows : j + 1 == w) continue;
                near[i].at[near[i].n++] = b;
                near[b].at[near[b].n++] = i;
                degree[i]++;
                degree[b]++;
                e.cost = tile / 2 * distance(x, k, i, b);
                if (e.cost <= limit && push(&heap, e)) goto done;
            }
    while (heap.n) {
        Edge e = pop(&heap);
        int a = e.a, b = e.b, count = 0, old, both;
        double na, nb, total;
        if (root[a] != a || root[b] != b || version[a] != e.va || version[b] != e.vb) continue;
        if (degree[a] < degree[b]) { a = e.b; b = e.a; }
        na = size[a];
        nb = size[b];
        total = size[a] = na + nb;
        for (i = 0; i < k; i++) {
            double *p = x + (size_t)a * k + i;
            *p = (*p * na + x[(size_t)b * k + i] * nb) / total;
        }
        root[b] = a;
        version[a]++;
        /* neighbours of a, then those only b had; lists hold old names, so look up and mark */
        old = ++stamp;
        for (i = 0; i < near[a].n; i++) {
            int c = find(root, near[a].at[i]);
            if (c != a && mark[c] != old) { mark[c] = old; found[count++] = c; }
        }
        both = ++stamp;
        for (i = 0; i < near[b].n; i++) {
            int c = find(root, near[b].at[i]);
            if (c == a || mark[c] == both) continue;
            if (mark[c] == old) degree[c]--; /* it touched a and b, now one area */
            else found[count++] = c;
            mark[c] = both;
        }
        free(near[b].at);
        near[b].at = NULL;
        near[b].n = 0;
        if (count > near[a].room) {
            free(near[a].at);
            near[a].room = 2 * count;
            if (!(near[a].at = malloc(2 * (size_t)count * sizeof(int)))) goto done;
        }
        memcpy(near[a].at, found, count * sizeof(int));
        near[a].n = degree[a] = count;
        for (i = 0; i < count; i++) {
            Edge f = {0, a, found[i], version[a], version[found[i]]};
            double nc = size[found[i]];
            f.cost = distance(x, k, a, found[i]) * (total * nc / (total + nc));
            if (f.cost <= limit && push(&heap, f)) goto done;
        }
    }
    for (i = 0; i < n; i++) root[i] = find(root, i);
    bad = 0;
done:
    if (near) for (i = 0; i < n; i++) free(near[i].at);
    free(near); free(heap.at); free(size); free(version); free(degree); free(mark); free(found);
    return bad;
}

static PyObject *py_merge_tiles(PyObject *self, PyObject *args) {
    Py_buffer x, root;
    int k, rows, w, bad = -1;
    double tile, limit;
    (void)self;
    if (!PyArg_ParseTuple(args, "w*iiiddw*", &x, &k, &rows, &w, &tile, &limit, &root)) return NULL;
    if (k < 1 || rows < 0 || w < 0 || x.len != (Py_ssize_t)rows * w * k * (Py_ssize_t)sizeof(double)
        || root.len != (Py_ssize_t)rows * w * (Py_ssize_t)sizeof(int)) {
        PyErr_SetString(PyExc_ValueError, "buffer sizes don't match k, rows and w");
    } else {
        Py_BEGIN_ALLOW_THREADS
        bad = merge_tiles(x.buf, k, rows, w, tile, limit, root.buf);
        Py_END_ALLOW_THREADS
        if (bad) PyErr_NoMemory();
    }
    PyBuffer_Release(&x);
    PyBuffer_Release(&root);
    if (bad) return NULL;
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"merge_tiles", py_merge_tiles, METH_VARARGS, "merge_tiles(x, k, rows, w, tile, limit, root)"},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_merge", NULL, -1, methods, NULL, NULL,
                                    NULL, NULL};
PyMODINIT_FUNC PyInit__merge(void) { return PyModule_Create(&module); }
