import torch
import numpy as np


class NTUGraph:
    def __init__(self, mode="random", num_filter=8, init_std=0.02, init_off=0.04):
        self.num_node = 25

        neighbor_base = [
            (1, 2), (2, 21), (3, 21), (4, 3),
            (5, 21), (6, 5), (7, 6), (8, 7),
            (9, 21), (10, 9), (11, 10), (12, 11),
            (13, 1), (14, 13), (15, 14), (16, 15),
            (17, 1), (18, 17), (19, 18), (20, 19),
            (22, 8), (23, 8), (24, 12), (25, 12)
        ]

        self.inward = [(i - 1, j - 1) for i, j in neighbor_base]
        self.outward = [(j, i) for i, j in self.inward]
        self.self_link = [(i, i) for i in range(self.num_node)]

        if mode == "random":
            A = np.random.randn(num_filter, self.num_node, self.num_node)
            A = A * init_std + init_off

        elif mode == "spatial":
            A = self._spatial_graph()

        else:
            raise ValueError(f"Unsupported graph mode: {mode}")

        self.A = torch.tensor(A, dtype=torch.float32)

    def _edge2mat(self, edges):
        A = np.zeros((self.num_node, self.num_node), dtype=np.float32)

        for i, j in edges: A[j, i] = 1.0

        return A

    @staticmethod
    def _normalize_digraph(A):
        degree = A.sum(axis=0)

        D = np.zeros_like(A)

        for i in range(A.shape[0]):
            if degree[i] > 0:
                D[i, i] = degree[i] ** -1

        return A @ D

    def _spatial_graph(self):
        I = self._edge2mat(self.self_link)

        inward = self._normalize_digraph(self._edge2mat(self.inward))

        outward = self._normalize_digraph(self._edge2mat(self.outward))

        return np.stack([I, inward, outward], axis=0)