# -*- coding: utf-8 -*-
from Pyro4 import expose
import time


class Solver(object):
    def __init__(self, workers=None, input_file_name=None, output_file_name=None):
        self.input_file_name = input_file_name
        self.output_file_name = output_file_name
        self.workers = workers or []
        print("started, workers amount: %d" % len(self.workers))

    def solve(self):
        print("started 2")
        print("workers %d" % len(self.workers))

        n, m, p, A, B = self.read_input()
        print("input: A = %dx%d, B = %dx%d" % (n, m, m, p))

        num_workers = len(self.workers)

        if num_workers == 0:
            print("no workers, master is running")
            t_start = time.time()
            C = self._mul_block(A, B)
            t_end = time.time()
            used_workers = 0
            worker_times = []  #no workers
            master_time = t_end - t_start
        else:

            print("parallel with %d workers" % num_workers)
            mapped = []


            rows_per_worker = (n + num_workers - 1) / num_workers

            start = 0
            for i in xrange(num_workers):
                if start >= n:
                    break

                end = start + rows_per_worker
                if end > n:
                    end = n

                sub_A = A[start:end]
                print("map %d rows [%d, %d)" % (i, start, end))

                mapped.append(self.workers[i].mymap(sub_A, B))

                start = end

            C, worker_times = self.myreduce(mapped)
            used_workers = num_workers
            master_time = None

        self.write_output(C, used_workers, worker_times, master_time)
        print("job finished")


    @staticmethod
    def _mul_block(sub_A, B):
        r = len(sub_A)
        if r == 0:
            return []

        m = len(sub_A[0])
        if len(B) != m:
            raise ValueError("incompatible shapes: A has %d cols, B has %d rows" % (m, len(B)))

        p = len(B[0])
        C_block = [[0.0 for _ in xrange(p)] for _ in xrange(r)]

        for i in xrange(r):
            for k in xrange(p):
                s = 0.0
                for j in xrange(m):
                    s += sub_A[i][j] * B[j][k]
                C_block[i][k] = s

        return C_block


    @staticmethod
    @expose
    def mymap(sub_A, B):
        print("mymap called, rows: %d" % len(sub_A))
        t_start = time.time()
        C_block = Solver._mul_block(sub_A, B)
        t_end = time.time()
        elapsed = t_end - t_start
        return (C_block, elapsed)

    @staticmethod
    @expose
    def myreduce(mapped):
        print("reduce")
        C_rows = []
        worker_times = []

        for idx, block in enumerate(mapped):
            print("reduce loop %d" % idx)
            value = getattr(block, "value", block)
            # value is (C_block, elapsed)
            C_block, elapsed = value
            C_rows.extend(C_block)
            worker_times.append(elapsed)

        print("reduce done")
        return C_rows, worker_times


    def read_input(self):

        f = open(self.input_file_name, "r")

        header = f.readline().strip()
        parts = header.split()
        if len(parts) != 3:
            f.close()
            raise ValueError("first line must contain exactly 3 integers: n m p")

        n = int(parts[0])
        m = int(parts[1])
        p = int(parts[2])

        A = []
        for _ in xrange(n):
            line = f.readline()
            if not line:
                f.close()
                raise ValueError("not enough rows for A")
            row = [float(x) for x in line.split()]
            if len(row) != m:
                f.close()
                raise ValueError("row in A has wrong length")
            A.append(row)

        B = []
        for _ in xrange(m):
            line = f.readline()
            if not line:
                f.close()
                raise ValueError("not enough rows for B")
            row = [float(x) for x in line.split()]
            if len(row) != p:
                f.close()
                raise ValueError("row in B has wrong length")
            B.append(row)

        f.close()
        return n, m, p, A, B

    def write_output(self, C, used_workers, worker_times, master_time):
        n = len(C)
        p = len(C[0]) if n > 0 else 0

        f = open(self.output_file_name, "w")
        f.write("workers: %d\n" % used_workers)

        if used_workers > 0 and worker_times:
            parts = []
            for idx, t in enumerate(worker_times):
                parts.append("w%d=%.6f" % (idx, t))
            f.write("worker_times_sec: %s\n" % ",".join(parts))
        else:
            if master_time is not None:
                f.write("master_time_sec: %.6f\n" % master_time)

        f.write("%d %d\n" % (n, p))
        for row in C:
            f.write(" ".join(str(v) for v in row))
            f.write("\n")
        f.close()
        print("output done")
