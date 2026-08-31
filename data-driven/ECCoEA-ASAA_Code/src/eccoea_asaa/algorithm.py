"""Core ECCoEA-ASAA implementation.

The public interface is eccoea_asaa.runner.run_experiment. This module keeps
the numerical implementation close to the research code while removing
experiment-notebook artifacts and import-time side effects.
"""

import random
import time
from pathlib import Path

import numpy as np
import numpy.linalg as la

from .benchmarks import (
    ackley,
    ellipsoid,
    griewank,
    rastrigin,
    rosenbrock,
    schwefel,
    shifted_rastrigin,
    shifted_rotated_rastrigin,
    shifted_rotated_weierstrass,
    shifted_sphere,
    shifted_step,
)
from .cec2013 import (
    CEC_F1,
    CEC_F2,
    CEC_F3,
    CEC_F4,
    CEC_F5,
    CEC_F6,
    CEC_F7,
    CEC_F8,
    CEC_F9,
    CEC_F10,
    CEC_F11,
    CEC_F12,
    CEC_F13,
    CEC_F14,
    CEC_F15,
    CEC_F16,
    CEC_F17,
    CEC_F18,
    CEC_F19,
    CEC_F20,
    lhs,
)

OUTPUT_DIR = Path("results")
ROUND_AGGREGATION = "latest"
INITIAL_SAMPLE_SIZE: int | None = None
EDGE_POPULATION_SIZE = 100
MAX_EVALUATIONS: int | None = None
CLOUD_POPULATION_SIZE = 100
CLOUD_ITERATIONS = 100


EDGE_DICT = {}

ENSEMBLE_MODE = None

MODEL_MODE = None

EA_MODE = None

NEW_BENCHMARK = None


def configure_runtime(
    *,
    output_dir: Path,
    round_aggregation: str = 'latest',
    initial_sample_size: int | None = None,
    edge_population_size: int = 100,
    max_evaluations: int | None = None,
    cloud_population_size: int = 100,
    cloud_iterations: int = 100,
) -> None:
    """Configure one experiment without exposing implementation globals."""
    if round_aggregation not in {'median', 'latest'}:
        raise ValueError("round_aggregation must be 'median' or 'latest'")
    if initial_sample_size is not None and initial_sample_size < edge_population_size:
        raise ValueError('initial_sample_size must be at least edge_population_size')
    global OUTPUT_DIR, ROUND_AGGREGATION, INITIAL_SAMPLE_SIZE
    global EDGE_POPULATION_SIZE, MAX_EVALUATIONS
    global CLOUD_POPULATION_SIZE, CLOUD_ITERATIONS, EDGE_DICT
    OUTPUT_DIR = Path(output_dir)
    ROUND_AGGREGATION = round_aggregation
    INITIAL_SAMPLE_SIZE = initial_sample_size
    EDGE_POPULATION_SIZE = edge_population_size
    MAX_EVALUATIONS = max_evaluations
    CLOUD_POPULATION_SIZE = cloud_population_size
    CLOUD_ITERATIONS = cloud_iterations
    EDGE_DICT = {}

def LHSample(D, bounds, N):
    """Generate N Latin-hypercube samples within D parameter bounds."""
    result = np.empty([N, D])
    temp = np.empty([N])
    d = 1.0 / N
    for i in range(D):
        for j in range(N):
            temp[j] = np.random.uniform(low=j * d, high=(j + 1) * d, size=1)[0]
        np.random.shuffle(temp)
        for j in range(N):
            result[j, i] = temp[j]
    b = np.array(bounds)
    lower_bounds = b[:, 0]
    upper_bounds = b[:, 1]
    if np.any(lower_bounds > upper_bounds):
        raise ValueError('lower LHS bounds must not exceed upper bounds')
    np.add(np.multiply(result, upper_bounds - lower_bounds, out=result), lower_bounds, out=result)
    return result

def sqdist(X, Y):
    dx = X.shape[0]
    dim = X.shape[1]
    if Y.ndim == 1:
        d = np.empty([dx])
        for i in range(dx):
            d[i] = 0
            for k in range(dim):
                d[i] = d[i] + (X[i, k] - Y[k]) ** 2
    else:
        dy = Y.shape[0]
        d = np.empty([dx, dy])
        for i in range(dx):
            for j in range(dy):
                d[i, j] = 0
                for k in range(dim):
                    d[i, j] = d[i, j] + (X[i, k] - Y[j, k]) ** 2
    d = np.sqrt(d)
    return d

class Timer:

    def __init__(self):
        self.start_time = time.time()

    def during(self):
        return time.time() - self.start_time

class SurrogateBenchmark_Cloud:

    def __init__(self, func_num, dim):
        self.__nfunc_ = func_num
        self.__dim_ = dim
        self.ub = np.ones(dim) * self.get_ubound()
        self.lb = np.ones(dim) * self.get_lbound()

    def get_lbound(self):
        result = 0
        if self.__nfunc_ == 1:
            result = -5.12
        elif self.__nfunc_ == 2:
            result = -2.048
        elif self.__nfunc_ == 3:
            result = -32.768
        elif self.__nfunc_ == 4:
            result = -600
        elif self.__nfunc_ == 5 or self.__nfunc_ == 6:
            result = -20
        elif self.__nfunc_ == 7 or self.__nfunc_ == 8:
            result = -5
        elif self.__nfunc_ == 9:
            result = -0.5
        elif self.__nfunc_ == 10:
            result = -np.pi
        elif self.__nfunc_ == 11:
            result = -100
        elif self.__nfunc_ == 12:
            result = -5
        return result

    def get_ubound(self):
        result = 0
        if self.__nfunc_ == 1:
            result = 5.12
        elif self.__nfunc_ == 2:
            result = 2.048
        elif self.__nfunc_ == 3:
            result = 32.768
        elif self.__nfunc_ == 4:
            result = 600
        elif self.__nfunc_ == 5 or self.__nfunc_ == 6:
            result = 20
        elif self.__nfunc_ == 7 or self.__nfunc_ == 8:
            result = 5
        elif self.__nfunc_ == 9:
            result = 0.5
        elif self.__nfunc_ == 10:
            result = np.pi
        elif self.__nfunc_ == 11:
            result = 100
        elif self.__nfunc_ == 12:
            result = 5
        return result

    def get_dimension(self):
        return self.__dim_

class SurrogateBenchmark_Edge:
    """Client-local objective, bounds, and expensive-evaluation budget."""
    __nfunc_ = -1
    __functions_ = {1: ellipsoid, 2: rosenbrock, 3: ackley, 4: griewank, 5: shifted_sphere, 6: shifted_step, 7: shifted_rastrigin, 8: shifted_rotated_rastrigin, 9: shifted_rotated_weierstrass, 10: schwefel}
    __typesname_ = {1: 'Random', 2: 'LHS_District'}
    __f_ = None
    __maxfes_ = -1
    __dim_ = -1
    __funcname_ = {1: 'ellipsoid', 2: 'rosenbrock', 3: 'ackley', 4: 'griewank', 5: 'shifted_sphere', 6: 'shifted_step', 7: 'shifted_rastrigin', 8: 'shifted_rotated_rastrigin', 9: 'shifted_rotated_weierstrass', 10: 'schwefel'}

    def __init__(self, nofunc, dim, types, datano):
        if NEW_BENCHMARK == 1:
            self.__functions_ = {1: CEC_F1, 2: CEC_F2, 3: CEC_F3, 4: CEC_F4, 5: CEC_F5, 6: CEC_F6, 7: CEC_F7, 8: CEC_F8, 9: CEC_F9, 10: CEC_F10, 11: CEC_F11, 12: CEC_F12, 13: CEC_F13, 14: CEC_F14, 15: CEC_F15, 16: CEC_F16, 17: CEC_F17, 18: CEC_F18, 19: CEC_F19, 20: CEC_F20}
            self.__funcname_ = {1: 'CEC_F1', 2: 'CEC_F2', 3: 'CEC_F3', 4: 'CEC_F4', 5: 'CEC_F5', 6: 'CEC_F6', 7: 'CEC_F7', 8: 'CEC_F8', 9: 'CEC_F9', 10: 'CEC_F10', 11: 'CEC_F11', 12: 'CEC_F12', 13: 'CEC_F13', 14: 'CEC_F14', 15: 'CEC_F15', 16: 'CEC_F16', 17: 'CEC_F17', 18: 'CEC_F18', 19: 'CEC_F19', 20: 'CEC_F20'}
        self.__nfunc_ = nofunc
        self.__f_ = self.__functions_[self.__nfunc_]
        self.__dim_ = dim
        self.__types_ = types
        self.datano = datano
        self.ub = np.ones(dim) * self.get_ubound()
        self.lb = np.ones(dim) * self.get_lbound()
        if dim == 10:
            self.__maxfes_ = 500
        elif dim == 20:
            self.__maxfes_ = 800
        else:
            self.__maxfes_ = 1000
        if MAX_EVALUATIONS is not None:
            self.__maxfes_ = MAX_EVALUATIONS

    def get_lbound(self):
        if NEW_BENCHMARK == 1:
            return -100
        result = 0
        if self.__nfunc_ == 1:
            result = -5.12
        elif self.__nfunc_ == 2:
            result = -2.048
        elif self.__nfunc_ == 3:
            result = -32.768
        elif self.__nfunc_ == 4:
            result = -600
        elif self.__nfunc_ == 5 or self.__nfunc_ == 6:
            result = -20
        elif self.__nfunc_ == 7 or self.__nfunc_ == 8:
            result = -5
        elif self.__nfunc_ == 9:
            result = -0.5
        elif self.__nfunc_ == 10:
            result = -np.pi
        elif self.__nfunc_ == 11:
            result = -100
        elif self.__nfunc_ == 12:
            result = -5
        return result

    def get_ubound(self):
        if NEW_BENCHMARK == 1:
            return 100
        result = 0
        if self.__nfunc_ == 1:
            result = 5.12
        elif self.__nfunc_ == 2:
            result = 2.048
        elif self.__nfunc_ == 3:
            result = 32.768
        elif self.__nfunc_ == 4:
            result = 600
        elif self.__nfunc_ == 5 or self.__nfunc_ == 6:
            result = 20
        elif self.__nfunc_ == 7 or self.__nfunc_ == 8:
            result = 5
        elif self.__nfunc_ == 9:
            result = 0.5
        elif self.__nfunc_ == 10:
            result = np.pi
        elif self.__nfunc_ == 11:
            result = 100
        elif self.__nfunc_ == 12:
            result = 5
        return result

    def readData(self, num, EDGE_NUM=3):
        if self.__types_ == 1:
            X, Y = self.init_samples(func=self.evaluate, number=num, d=self.__dim_, xlb=self.lb[0], xub=self.ub[0])
        elif self.__types_ == 2:
            self.change_LHS_Dis_boundary()
            X, Y = self.init_samples(func=self.evaluate, number=num, d=self.__dim_, xlb=self.lb, xub=self.ub)
        return (X, Y.flatten())

    def generateData(self, num):
        dim = self.get_dimension()
        funcname = self.get_funcname()
        if self.__types_ == 1:
            generated_dir = OUTPUT_DIR / 'generated_data'
            generated_dir.mkdir(parents=True, exist_ok=True)
            filename = generated_dir / ('Rand_%s_%d_%d_%d.npz' % (funcname, dim, num, self.datano))
        elif self.__types_ == 2:
            generated_dir = OUTPUT_DIR / 'generated_data'
            generated_dir.mkdir(parents=True, exist_ok=True)
            filename = generated_dir / ('LHS_Dis_%s_%d_%d_%d.npz' % (funcname, dim, num, self.datano))
            self.change_LHS_Dis_boundary()
        DBX = np.random.rand(num, dim) * (self.ub - self.lb) + self.lb
        DBY = self.evaluate(DBX)
        np.savez(filename, X=DBX, Y=DBY)
        return (DBX, DBY)

    def change_LHS_Dis_boundary(self):
        dim = self.get_dimension()
        funcname = self.get_funcname()
        generated_dir = OUTPUT_DIR / 'generated_data'
        generated_dir.mkdir(parents=True, exist_ok=True)
        filename = generated_dir / ('LHS_Dis_boundary_%s_%d_%d.npz' % (funcname, dim, self.datano))
        try:
            boundary = np.load(filename)
        except:
            self.generate_LHS_Dis_boundary()
            boundary = np.load(filename)
        self.ub = boundary['ub']
        self.lb = boundary['lb']

    def generate_LHS_Dis_boundary(self, EDGE_NUM=3):
        dim = self.get_dimension()
        funcname = self.get_funcname()
        print('generating non-IID client boundaries')
        bounds = np.broadcast_to([self.get_lbound(), self.get_ubound()], [dim, 2])
        seedX = LHSample(dim, bounds, EDGE_NUM)
        d = sqdist(seedX, seedX)
        for datano in range(0, EDGE_NUM):
            mdist = np.max(d[datano, ...])
            ub = np.min([seedX[datano, ...] + mdist * 0.414, np.ones(dim) * self.get_ubound()], axis=0)
            lb = np.max([seedX[datano, ...] - mdist * 0.414, np.ones(dim) * self.get_lbound()], axis=0)
            generated_dir = OUTPUT_DIR / 'generated_data'
            generated_dir.mkdir(parents=True, exist_ok=True)
            filen = generated_dir / ('LHS_Dis_boundary_%s_%d_%d.npz' % (funcname, dim, datano))
            np.savez(filen, ub=ub, lb=lb)

    def evaluate(self, x):
        assert x.shape[-1] == self.get_dimension()
        return self.__f_(x)

    def get_dimension(self):
        return self.__dim_

    def get_funcname(self):
        return self.__funcname_[self.__nfunc_]

    def get_maxfes(self):
        return self.__maxfes_

    def in_boundary(self, X):
        if X.ndim == 1:
            dim = X.shape[0]
            b = np.ones(1) == 1
            for d in range(0, dim):
                low = X[d] >= self.lb[d]
                up = X[d] <= self.ub[d]
                b = b & low & up
        else:
            NP = X.shape[0]
            dim = X.shape[1]
            b = np.ones(NP) == 1
            for d in range(0, dim):
                low = X[..., d] >= self.lb[d]
                up = X[..., d] <= self.ub[d]
                b = b & low & up
        return b

    def init_samples(self, func, number, d, xlb, xub):
        X_init = self.initialize_pop(number, d, xlb, xub)
        Y_init = np.zeros(number)
        for i in range(number):
            Y_init[i] = func(X_init[i, :])
        return (np.array(X_init), np.array(Y_init).reshape(-1, 1))

    def lhsamp(self, n, d):
        S = np.zeros((n, d))
        for i in range(d):
            S[:, i] = (np.random.uniform(0, 1, n) + np.random.permutation(n)) / n
        return S

    def initialize_pop(self, n, d, lb, ub):
        result = lhs(d, samples=n)
        POP = result * (ub - lb) + lb
        return POP

class RBFN:
    """Radial-basis-function surrogate used at each edge."""

    def __init__(self, centers, ibias, linw, obias=0):
        self.centers = centers
        self.ibias = ibias
        self.linw = linw
        self.obias = obias

    def sim(self, x):
        """
        Run the network over a single input and return the output value
        """
        v = np.atleast_2d(x)[:, np.newaxis] - self.centers[np.newaxis, :]
        v = np.sqrt((v ** 2.0).sum(-1)) * self.ibias
        v = np.exp(-v ** 2.0)
        v = np.dot(v, self.linw) + self.obias
        return v

    def _input_size(self):
        try:
            return self.centers.shape[1]
        except AttributeError:
            return -1
    input_size = property(_input_size)

    def _output_size(self):
        try:
            return self.linw.shape[1]
        except AttributeError:
            return -1
    output_size = property(_output_size)

    def export_model_dict(self):
        dict = {'centers': self.centers.tolist(), 'ibias': self.ibias, 'linw': self.linw.tolist(), 'obias': self.obias}
        return dict

class Model:
    """AdaAggregation model used by the cloud optimizer."""

    def __init__(self, edge_dict):
        self.edge_dict = edge_dict
        self.gmodel_dict = {}
        self.gerror_dict = {}
        self.centers_dict = {}
        self.ibias_dict = {}
        self.linw_dict = {}
        self.gmodel = None
        self._prepare()

    def _prepare(self, EDGE_NUM=3):
        for i in range(EDGE_NUM):
            centers = np.array(self.edge_dict[i].gmodel['centers'])
            ibias = np.float64(self.edge_dict[i].gmodel['ibias'])
            linw = np.array(self.edge_dict[i].gmodel['linw'])
            self.gmodel_dict[i] = RBFN(centers=centers, ibias=ibias, linw=linw)
            self.gerror_dict[i] = np.float64(self.edge_dict[i].gerror)

    def cal_fitness(self, X):
        if ENSEMBLE_MODE == 0:
            return self._cal_fitness_origin(X)
        elif ENSEMBLE_MODE == 1:
            return self._cal_fitness_naive(X)
        elif ENSEMBLE_MODE == 2:
            return self._cal_fitness_origin(X)
        else:
            return self._cal_fitness_single(X)

    def _cal_fitness_origin(self, X, EDGE_NUM=3):
        sb = self._sb
        gmodel = self.gmodel_dict
        gerror = self.gerror_dict
        NP = X.shape[0]
        w = np.empty([NP, EDGE_NUM])
        sumt = np.zeros(NP)
        Y = np.zeros(NP)
        for i in range(0, EDGE_NUM):
            sumt = sumt + sb(i, X)
        sum_of_sb_gerror = sum([sb(i, X) * gerror[i] for i in range(EDGE_NUM)])
        for i in range(0, EDGE_NUM):
            w[..., i] = 1.0 / EDGE_NUM * (sumt == 0) + sb(i, X) * (sumt == 1) + (sumt > 1) * (sb(i, X) * (1.0 / (sumt - 1)) * (1.0 - gerror[i] / sum_of_sb_gerror))
            Y = Y + gmodel[i].sim(X) * w[..., i]
        return Y

    def _cal_fitness_naive(self, X, EDGE_NUM=3):
        sb = self._sb
        gmodel = self.gmodel_dict
        NP = X.shape[0]
        w = np.empty([NP, EDGE_NUM])
        sumt = np.zeros(NP)
        Y = np.zeros(NP)
        for i in range(0, EDGE_NUM):
            sumt = sumt + sb(i, X)
        for i in range(0, EDGE_NUM):
            w[..., i] = np.divide(sb(i, X), sumt, out=np.zeros_like(sumt), where=sumt != 0) + (sumt == 0) * 1.0 / EDGE_NUM
            Y = Y + gmodel[i].sim(X) * w[..., i]
        return Y

    def _cal_fitness_single(self, X, EDGE_NUM=3):
        return self.gmodel_dict[random.randint(0, EDGE_NUM - 1)].sim(X)

    def _cal_fitness_model_merge(self, X):
        Y = self.gmodel.sim(X)
        return Y

    def _in_boundary(self, X, lb, ub):
        if X.ndim == 1:
            dim = X.shape[0]
            b = np.ones(1) == 1
            for d in range(0, dim):
                low = X[d] >= lb[d]
                up = X[d] <= ub[d]
                b = b & low & up
        else:
            NP = X.shape[0]
            dim = X.shape[1]
            b = np.ones(NP) == 1
            for d in range(0, dim):
                low = X[..., d] >= lb[d]
                up = X[..., d] <= ub[d]
                b = b & low & up
        return b

    def _sb(self, i, X):
        lb = np.array(self.edge_dict[i].lb)
        ub = np.array(self.edge_dict[i].ub)
        return self._in_boundary(X, lb, ub)

    def _model_merge(self, EDGE_NUM=3):
        for i in range(EDGE_NUM):
            center = self.centers_dict[i]
            index = np.sum(np.square(center), axis=1)
            arg_index = np.argsort(index)
            self.centers_dict[i] = self.centers_dict[i][arg_index]
            self.linw_dict[i] = self.linw_dict[i][arg_index]
        merge_centers = None
        merge_ibias = None
        merge_linw = None
        for i in range(EDGE_NUM):
            if merge_centers is None:
                merge_centers = self.centers_dict[i]
                merge_ibias = self.ibias_dict[i]
                merge_linw = self.linw_dict[i]
            else:
                merge_centers = merge_centers + self.centers_dict[i]
                merge_ibias = merge_ibias + self.ibias_dict[i]
                merge_linw = merge_linw + self.linw_dict[i]
        merge_centers = merge_centers / EDGE_NUM
        merge_ibias = merge_ibias / EDGE_NUM
        merge_linw = merge_linw / EDGE_NUM
        gmodel = RBFN(centers=merge_centers, ibias=merge_ibias, linw=merge_linw)
        return gmodel

class RCGA:
    """Real-coded genetic algorithm used by the cloud."""

    def __init__(self, f_main, model, pop_size=100, max_iter=100):
        self.f_main = f_main
        self.model = model
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.dim = self.f_main.get_dimension()
        self.lb = np.array([self.f_main.get_lbound() for i in range(self.dim)])
        self.ub = np.array([self.f_main.get_ubound() for i in range(self.dim)])

    def exec(self):
        pop_size = self.pop_size
        d = self.dim
        lb, ub = (self.lb, self.ub)
        max_iter = self.max_iter
        pop_rand = self.initialize_pop(pop_size, d, lb[0], ub[0])
        pop_fitness = self.model.cal_fitness(pop_rand)
        generation = 0
        while generation < max_iter:
            temp1 = np.random.randint(0, pop_size, pop_size)
            temp2 = np.random.randint(0, pop_size, pop_size)
            pop_parent = np.zeros((pop_size, d))
            for i in range(pop_size):
                if pop_fitness[temp1[i]] <= pop_fitness[temp2[i]]:
                    pop_parent[i] = pop_rand[temp1[i]]
                else:
                    pop_parent[i] = pop_rand[temp2[i]]
            dis_c = 1
            mu = np.random.rand(int(pop_size / 2), d)
            idx1 = [i for i in range(0, pop_size, 2)]
            idx2 = [i + 1 for i in range(0, pop_size, 2)]
            parent1 = pop_parent[idx1, :]
            parent2 = pop_parent[idx2, :]
            element_min = np.minimum(parent1, parent2)
            element_max = np.maximum(parent1, parent2)
            tmp_min = np.minimum(element_min - lb, ub - element_max)
            beta = 1 + 2 * tmp_min / np.maximum(abs(parent2 - parent1), 1e-06)
            alpha = 2 - beta ** (-dis_c - 1)
            betaq = self._power(alpha * mu, 1 / (dis_c + 1)) * (mu <= 1 / alpha) + self._power(1.0 / (2 - alpha * mu), 1 / (dis_c + 1)) * (mu > 1.0 / alpha)
            betaq = betaq * self._power(-1, np.random.randint(0, 2, (int(pop_size / 2), d)))
            betaq[np.random.rand(int(pop_size / 2), d) > 0.5] = 1
            offspring1 = 0.5 * ((1 + betaq) * parent1 + (1 - betaq) * parent2)
            offspring2 = 0.5 * ((1 - betaq) * parent1 + (1 + betaq) * parent2)
            pop_crossover = np.vstack((offspring1, offspring2))
            dis_m = 1
            pro_m = 1 / d
            rand_var = np.random.rand(pop_size, d)
            mu = np.random.rand(pop_size, d)
            deta = np.minimum(pop_crossover - lb, ub - pop_crossover) / (ub - lb)
            detaq = np.zeros((pop_size, d))
            position1 = (rand_var <= pro_m) * (mu <= 0.5)
            position2 = (rand_var <= pro_m) * (mu > 0.5)
            tmp1 = 2 * mu[position1] + (1 - 2 * mu[position1]) * self._power(1 - deta[position1], dis_m + 1)
            detaq[position1] = self._power(tmp1, 1 / (dis_m + 1)) - 1
            tmp2 = 2 * (1 - mu[position2]) + 2 * (mu[position2] - 0.5) * self._power(1 - deta[position2], dis_m + 1)
            detaq[position2] = 1 - self._power(tmp2, 1 / (dis_m + 1))
            pop_mutation = pop_crossover + detaq * (ub - lb)
            pop_mutation_fitness = self.model.cal_fitness(pop_mutation)
            pop_rand_iter = np.vstack((pop_rand, pop_mutation))
            pop_fitness_iter = np.concatenate((pop_fitness, pop_mutation_fitness))
            sorted_fit_index = np.argsort(pop_fitness_iter)
            pop_rand = pop_rand_iter[sorted_fit_index[0:pop_size], :]
            pop_fitness = pop_fitness_iter[sorted_fit_index[0:pop_size]]
            generation += 1
        p_min = pop_rand[0, :].flatten()
        temp_best = pop_fitness[0].flatten()
        return p_min

    def _power(self, mat1, mat2):
        return np.sign(mat1) * np.power(np.abs(mat1), mat2)

    def lhsamp(self, n, d):
        S = np.zeros((n, d))
        for i in range(d):
            S[:, i] = (np.random.uniform(0, 1, n) + np.random.permutation(n)) / n
        return S

    def initialize_pop(self, n, d, lb, ub):
        result = lhs(d, samples=n)
        POP = result * (ub - lb) + lb
        return POP

class SLPSO:
    """Optional social-learning PSO retained from the ECCoEA framework."""

    def __init__(self, f_main, model, M=100, gimprove=20):
        self.f_main = f_main
        self.model = model
        self.M = M
        self.gimprove = gimprove
        self.dim = self.f_main.get_dimension()
        self.NP = int(self.M + np.floor(self.dim / 10))
        self.bounds = np.broadcast_to([self.f_main.get_lbound(), self.f_main.get_ubound()], [self.dim, 2])
        self.DBX = self.LHSample(self.dim, self.bounds, self.NP)

    def exec(self):
        kesi = 0.01 * self.dim / self.M
        X = self._sample()
        Y = self.model.cal_fitness(X)
        gbestY = np.min(Y)
        gbestX = X[np.argmin(Y), ...]
        V = np.zeros([self.NP, self.dim])
        g = 0
        pl = np.zeros(self.NP)
        for i in range(0, self.NP):
            pl[i] = (1 - i / self.NP) ** (0.5 * np.log(np.ceil(self.NP / self.M)))
        while g < self.gimprove:
            Yindex = np.argsort(-Y)
            X = X[Yindex, ...]
            Y = Y[Yindex]
            V = V[Yindex, ...]
            r1 = np.random.rand()
            r2 = np.random.rand()
            r3 = np.random.rand()
            for i in range(0, self.NP - 1):
                pi = np.random.rand()
                if pi < pl[i]:
                    k = np.random.randint(i + 1, self.NP)
                    for j in range(0, self.dim):
                        meanj = np.mean(X[..., j])
                        V[i, j] = r1 * V[i, j] + r2 * (X[k, j] - X[i, j]) + r3 * kesi * (meanj - X[i, j])
                    X[i, ...] = X[i, ...] + V[i, ...]
                    X[i, ...] = np.maximum(X[i, ...], self.f_main.lb)
                    X[i, ...] = np.minimum(X[i, ...], self.f_main.ub)
            Y = self.model.cal_fitness(X)
            cbestY = np.min(Y)
            if cbestY < gbestY:
                gbestY = cbestY
                gbestX = X[np.argmin(Y), ...]
                g = 0
            else:
                g = g + 1
        return gbestX

    def LHSample(self, D, bounds, N):
        """Generate N Latin-hypercube samples within D parameter bounds."""
        result = np.empty([N, D])
        temp = np.empty([N])
        d = 1.0 / N
        for i in range(D):
            for j in range(N):
                temp[j] = np.random.uniform(low=j * d, high=(j + 1) * d, size=1)[0]
            np.random.shuffle(temp)
            for j in range(N):
                result[j, i] = temp[j]
        b = np.array(bounds)
        lower_bounds = b[:, 0]
        upper_bounds = b[:, 1]
        if np.any(lower_bounds > upper_bounds):
            raise ValueError('lower LHS bounds must not exceed upper bounds')
        np.add(np.multiply(result, upper_bounds - lower_bounds, out=result), lower_bounds, out=result)
        return result

    def _sample(self, save_rate=0.5):
        return self.LHSample(self.dim, self.bounds, self.NP)

    def _update_DB(self, X):
        self.DBX = np.concatenate((self.DBX, X), axis=0)

class OriginModel:
    """Non-adaptive RBF surrogate retained for ablation compatibility."""

    def __init__(self, DBX, DBY, dim, samplenum):
        self.DBX = DBX
        self.DBY = DBY
        self.dim = dim
        self.samplenum = samplenum
        self.gmodel = None
        self.gerror = None
        self.adaboost_mdoel = None

    def train_model(self, sampleX=None, sampleY=None):
        if sampleX is None:
            sampleX, sampleY = self._findnbest(self.DBX, self.DBY, self.samplenum)
        Dmax = np.max(sqdist(sampleX, sampleY))
        beta = Dmax * (self.dim * sampleX.shape[0]) ** (-1 / self.dim)
        self._train_rbfn(sampleX, sampleY, beta)
        self._cal_RMSE()
        return (self.gmodel, self.gerror)

    def update_DB(self, FX, FY):
        self.DBX = np.append(self.DBX, np.asarray([FX]), axis=0)
        self.DBY = np.append(self.DBY, np.asarray([FY]), axis=0)

    def _train_rbfn(self, I, O, gw=1.0):
        k = np.sqrt(-np.log(0.5)) / gw
        G = ((I[np.newaxis, :, :] - I[:, np.newaxis, :]) ** 2.0).sum(-1)
        G = np.exp(-(np.sqrt(G) * k) ** 2.0)
        W = la.lstsq(G, O)[0]
        self.gmodel = RBFN(centers=I, ibias=k, linw=W, obias=0)

    def _cal_RMSE(self):
        fitY = self.gmodel.sim(self.DBX)
        n = fitY.shape[0]
        self.gerror = np.sqrt(np.sum(np.square(fitY - self.DBY)) / n)

    def _findnbest(self, X, Y, num):
        Yindex = np.argsort(Y)
        SX = X[Yindex[0:num], ...]
        SY = Y[Yindex[0:num]]
        return (SX, SY)

class AdaboostModel:
    """AdaSurrogate sample reweighting and historical-model selection."""

    def __init__(self, DBX, DBY, dim, samplenum):
        self.DBX = DBX
        self.DBY = DBY
        self.dim = dim
        self.samplenum = samplenum
        self.gmodel = None
        self.gerror = None
        self.DB_weight = np.array([1.0 / samplenum for i in range(samplenum)])
        self.model_list = []
        self.model_weight = []
        self.model_alpha = None

    def train_model(self):
        self.DB_weight = self._adaboost_fixed()
        sampleX, sampleY = self._sample()
        Dmax = np.max(sqdist(sampleX, sampleX))
        beta = Dmax * (self.dim * sampleX.shape[0]) ** (-1 / self.dim)
        self.gmodel = self._train_rbfn(sampleX, sampleY, beta)
        self.DB_weight, self.model_alpha = self._adaboost_upd()
        self.model_list.append(self.gmodel)
        self.model_weight.append(self.model_alpha)
        if ROUND_AGGREGATION == 'median':
            self.gmodel, self.model_alpha = self._adaboost_ensemble()
        else:
            self.gmodel, self.model_alpha = self._adaboost_ensemble_2()
        self.gerror = self._cal_RMSE()
        return (self.gmodel, self.gerror)

    def newest_model(self):
        if ROUND_AGGREGATION == 'median':
            return self._adaboost_ensemble()
        return self._adaboost_ensemble_2()

    def update_DB(self, FX, FY):
        self.DBX = np.append(self.DBX, np.asarray([FX]), axis=0)
        self.DBY = np.append(self.DBY, np.asarray([FY]), axis=0)

    def _train_rbfn(self, I, O, gw=1.0):
        k = np.sqrt(-np.log(0.5)) / gw
        G = ((I[np.newaxis, :, :] - I[:, np.newaxis, :]) ** 2.0).sum(-1)
        G = np.exp(-(np.sqrt(G) * k) ** 2.0)
        W = la.lstsq(G, O)[0]
        gmodel = RBFN(centers=I, ibias=k, linw=W, obias=0)
        return gmodel

    def _cal_RMSE(self):
        if ENSEMBLE_MODE == 2:
            return self.model_alpha
        else:
            fitY = self.gmodel.sim(self.DBX)
            n = fitY.shape[0]
            gerror = np.sqrt(np.sum(np.square(fitY - self.DBY)) / n)
            return gerror

    def _findnbest(self, X, Y, num):
        Yindex = np.argsort(Y)
        SX = X[Yindex[0:num], ...]
        SY = Y[Yindex[0:num]]
        return (SX, SY)

    def _sample(self):
        n_samples = self.DBX.shape[0]
        probabilities = self.DB_weight / np.sum(self.DB_weight)
        indices = np.random.choice(np.arange(n_samples), size=self.samplenum, replace=False, p=probabilities)
        X_resampled = self.DBX[indices]
        Y_resampled = self.DBY[indices]
        return (X_resampled, Y_resampled)

    def _sample_2(self):
        pos_index = np.argsort(self.DBY)
        sorted_DBX = self.DBX[pos_index]
        sorted_DBY = self.DBY[pos_index]
        sorted_DB_weight = self.DB_weight[pos_index]
        total_samples = self.DBX.shape[0]
        alpha = 1.0
        beta = 2.0
        prob = 1.0 / np.log2(np.arange(2, total_samples + 2)) ** alpha * sorted_DB_weight ** beta
        sample_index = np.argsort(-prob)
        X_resampled = sorted_DBX[sample_index[0:self.samplenum]]
        Y_resampled = sorted_DBY[sample_index[0:self.samplenum]]
        return (X_resampled, Y_resampled)

    def _adaboost_upd(self):
        fitY = self.gmodel.sim(self.DBX)
        error = np.abs(self.DBY - fitY)
        error_max = np.max(error)
        error = (error / error_max) ** 2
        error_model = np.sum(self.DB_weight * error)
        model_alpha = error_model / (1 - error_model)
        DB_weight_upd = self.DB_weight * model_alpha ** (1 - error)
        sum_weight = np.sum(DB_weight_upd)
        DB_weight_upd = DB_weight_upd / sum_weight
        return (DB_weight_upd, model_alpha)

    def _adaboost_ensemble(self):
        index = np.array(self.model_weight)
        index = np.log(index ** (-1))
        arg_index = np.argsort(index)
        mid_index = arg_index[arg_index.shape[0] // 2]
        gmodel = self.model_list[mid_index]
        model_alp = self.model_weight[mid_index]
        return (gmodel, model_alp)

    def _adaboost_ensemble_2(self):
        return (self.model_list[-1], self.model_weight[-1])

    def _adaboost_fixed(self):
        _n = self.DBX.shape[0]
        _m = self.DB_weight.shape[0]
        DB_weight_upd = self.DB_weight
        if _n > _m:
            _max_weight = np.max(self.DB_weight)
            DB_weight_upd = np.append(self.DB_weight, [_max_weight] * (_n - _m))
            sum_weight = np.sum(DB_weight_upd)
            DB_weight_upd = DB_weight_upd / sum_weight
        return DB_weight_upd

class Cloud_Edge:
    """Cloud-side view of one edge client."""

    def __init__(self, rank, func_num, dim, types, datano):
        self.rank = rank
        self.func_num = func_num
        self.dim = dim
        self.types = types
        self.datano = datano
        self.lb = None
        self.ub = None
        self.gmodel = None
        self.gerror = None
        self.gbestY = None
        self.endflag = False

    def prepare(self, reset=False):
        send_dict = {'rank': self.rank, 'func_num': self.func_num, 'dim': self.dim, 'types': self.types, 'datano': self.datano, 'reset': reset}
        return_dict = edge_init(send_dict)
        self.lb = return_dict['lb']
        self.ub = return_dict['ub']
        self.gmodel = return_dict['gmodel']
        self.gerror = return_dict['gerror']
        self.gbestY = None
        self.endflag = False
        print(f'[edge {self.rank}] local bounds and surrogate initialized')

    def update(self, FX):
        send_dict = {'rank': self.rank, 'FX': FX.tolist()}
        return_dict = edge_update(send_dict)
        self.gmodel = return_dict['gmodel']
        self.gerror = return_dict['gerror']
        self.gbestY = return_dict['gbestY']
        self.endflag = return_dict['endflag']

    def call_for_bestX(self):
        send_dict = {'rank': self.rank}
        return_dict = edge_best(send_dict)
        print(f"[edge rank_{self.rank} upload bestX: {return_dict['bestX']}.]")
        return return_dict['bestX']

    def check_end(self):
        return self.endflag

class Edge_Edge:
    """Edge client with local data, PSO, and AdaSurrogate training."""

    def __init__(self, rank, func_num, dim, type, datano):
        self.rank = rank
        self.func_num = func_num
        self.dim = dim
        self.type = type
        self.datano = datano
        self.result_file, self.time_file = self._open_logfile()
        print(f'[F{func_num} edge {self.rank}] result files opened')
        self.f_sub = None
        self.samplenum = None
        self.DBX = None
        self.DBY = None
        self.NP = None
        self.X = None
        self.Y = None
        self.pbestX = None
        self.pbestY = None
        self.gbestX = None
        self.gbestY = None
        self.V = None
        self.FES = None
        self.maxFES = None
        self.model = None
        self.gmodel = None
        self.gerror = None
        self.timer = None

    def prepare(self):
        self._prepare_for_dataset()
        self._prepare_for_PSO(EDGE_POPULATION_SIZE)
        self._prepare_for_RBFN()
        self.timer = Timer()

    def update(self, FX):
        if self.f_sub.in_boundary(FX):
            FY = self.f_sub.evaluate(FX)
            self.model.update_DB(FX, FY)
            self.FES = self.FES + 1
            if FY < self.gbestY:
                self.gbestY = FY
                self.gbestX = FX
            g = np.argmin(self.pbestY)
            if FY < self.pbestY[g]:
                self.pbestX[g, ...] = FX
                self.pbestY[g] = FY
            if self.FES % (0.05 * self.maxFES) == 0:
                self.result_file.write('%.12f \t' % self.gbestY)
                self.result_file.flush()
                print('[FES=%d :the best fitness in edge rank %d:' % (self.FES, self.rank), self.gbestY)
        xf, c1, c2 = (0.7298, 1.05, 1.05)
        r1 = np.random.rand()
        r2 = np.random.rand()
        self.V = xf * (self.V + c1 * r1 * (self.pbestX - self.X) + c2 * r2 * (self.gbestX - self.X))
        self.X = self.X + self.V
        self.Y = self.gmodel.sim(self.X)
        update_buffer = []
        for i in range(0, self.NP):
            if self.Y[i] < self.pbestY[i]:
                update_buffer.append(i)
        update_buffer.sort(key=lambda x: self.evaluation_value(x), reverse=True)
        max_update = min(int(0.01 * self.maxFES), len(update_buffer))
        for i in range(max_update):
            idx = update_buffer[i]
            fitY = self.f_sub.evaluate(self.X[idx, ...])
            self.model.update_DB(self.X[idx, ...], fitY)
            if fitY < self.pbestY[idx]:
                self.pbestX[idx, ...] = self.X[idx, ...]
                self.pbestY[idx] = fitY
            if fitY < self.gbestY:
                self.gbestX = self.X[idx, ...]
                self.gbestY = fitY
            self.FES = self.FES + 1
            if self.FES % (0.05 * self.maxFES) == 0:
                self.result_file.write('%.12f \t' % self.gbestY)
                self.result_file.flush()
                print('[FES=%d :the best fitness in edge rank %d:' % (self.FES, self.rank), self.gbestY)
        gmodel_ret, gerror_ret = self.model.train_model()
        self.gmodel, self.gerror = self.model.newest_model()
        endflag = True if self.FES >= self.maxFES else False
        if endflag:
            print(f'edge rank_{self.rank} is exhausted!!')
            during = self.timer.during()
            self.time_file.write('%.6f\n' % during)
            self.time_file.flush()
            self.result_file.write('\n')
            self.result_file.flush()
        return (self.gbestY, gmodel_ret, gerror_ret, endflag)

    def _prepare_for_dataset(self):
        self.f_sub = SurrogateBenchmark_Edge(self.func_num, self.dim, self.type, self.datano)
        default_size = 100 if self.dim <= 50 else 150
        self.samplenum = INITIAL_SAMPLE_SIZE or default_size
        self.DBX, self.DBY = self.f_sub.readData(self.samplenum)

    def _prepare_for_PSO(self, NP=100):
        self.NP = NP
        X, Y = self._findnbest(self.DBX, self.DBY, self.NP)
        pbestX = X
        pbestY = Y
        gbestX = X[np.argmin(Y), ...]
        gbestY = np.min(Y)
        Xub = self.f_sub.ub
        Xlb = self.f_sub.lb
        Vmax = (Xub - Xlb) * 0.5
        Vub = Vmax
        Vlb = -Vmax
        V = np.random.rand(NP, self.dim) * (Vub - Vlb) + Vlb
        FES = self.DBY.shape[0]
        maxFES = self.f_sub.get_maxfes()
        self.X = X
        self.Y = Y
        self.pbestX = pbestX
        self.pbestY = pbestY
        self.gbestX = gbestX
        self.gbestY = gbestY
        self.V = V
        self.FES = FES
        self.maxFES = maxFES

    def _prepare_for_RBFN(self):
        if MODEL_MODE == 0:
            self.model = OriginModel(self.DBX, self.DBY, self.dim, self.samplenum)
        else:
            self.model = AdaboostModel(self.DBX, self.DBY, self.dim, self.samplenum)
        self.gmodel, self.gerror = self.model.train_model()

    def _findnbest(self, X, Y, num):
        Yindex = np.argsort(Y)
        SX = X[Yindex[0:num], ...]
        SY = Y[Yindex[0:num]]
        return (SX, SY)

    def _open_logfile(self):
        folder = OUTPUT_DIR / 'edge'
        folder.mkdir(parents=True, exist_ok=True)
        if self.type == 1:
            filename1 = folder / ('DSHPSO_Random_F%d_D%d_rank%d_result.txt' % (self.func_num, self.dim, self.rank))
            filename2 = folder / ('DSHPSO_Random_F%d_D%d_rank%d_time.txt' % (self.func_num, self.dim, self.rank))
        else:
            filename1 = folder / ('DSHPSO_LHS_Dis_F%d_D%d_rank%d_result.txt' % (self.func_num, self.dim, self.rank))
            filename2 = folder / ('DSHPSO_LHS_Dis_F%d_D%d_rank%d_time.txt' % (self.func_num, self.dim, self.rank))
        file1 = open(filename1, 'w')
        file2 = open(filename2, 'w')
        return (file1, file2)

    def close(self):
        """Close edge-level result handles after an experiment."""
        for handle in (self.result_file, self.time_file):
            if handle is not None and not handle.closed:
                handle.close()

    def evaluation_value(self, index):
        eps = 1e-05
        return (self.pbestY[index] - self.Y[index]) / (self.pbestY[index] - self.gbestY + eps)

class DSHPSO:
    """ECCoEA-ASAA experiment coordinator."""

    def __init__(self, func_num, dim, types, datano, total_run):
        self.func_num = func_num
        self.dim = dim
        self.types = types
        self.datano = datano
        self.total_run = total_run
        self.result_file, self.time_file = self._open_logfile()
        self.edge_dict = {}

    def prepare(self, EDGE_NUM=3):
        for i in range(EDGE_NUM):
            rank = i + 1
            self.edge_dict[i] = Cloud_Edge(rank, self.func_num, self.dim, self.types, self.datano)
            self.edge_dict[i].prepare()

    def exec(self, EDGE_NUM=3):
        for r in range(self.total_run):
            timer = Timer()
            f_main = SurrogateBenchmark_Cloud(self.func_num, self.dim)
            update = True
            while update:
                if EA_MODE == 0:
                    FX = SLPSO(f_main, Model(self.edge_dict)).exec()
                else:
                    FX = RCGA(
                        f_main,
                        Model(self.edge_dict),
                        pop_size=CLOUD_POPULATION_SIZE,
                        max_iter=CLOUD_ITERATIONS,
                    ).exec()
                for i in range(EDGE_NUM):
                    if not self.edge_dict[i].check_end():
                        self.edge_dict[i].update(FX)
                update = False
                for i in range(EDGE_NUM):
                    if not self.edge_dict[i].check_end():
                        update = True
            during = timer.during()
            print(f'run {r + 1} finished in {during:.3f} seconds')
            bestrank = -1
            bestY = -114514
            for i in range(EDGE_NUM):
                if bestrank == -1 or self.edge_dict[i].gbestY < bestY:
                    bestrank = i + 1
                    bestY = self.edge_dict[i].gbestY
            print('[best fitness is %.12f and in edge %d.]' % (np.min(bestY), bestrank))
            bestX = self.edge_dict[bestrank - 1].call_for_bestX()
            print('bestX=', bestX)
            self.time_file.write('%.6f\n' % during)
            self.time_file.flush()
            self.result_file.write('%.12f\n' % bestY)
            self.result_file.flush()
            for i in range(EDGE_NUM):
                self.edge_dict[i].prepare(reset=True)
        self.time_file.close()
        self.result_file.close()

    def _open_logfile(self):
        folder_path = OUTPUT_DIR / f'cloud_{ENSEMBLE_MODE}{MODEL_MODE}'
        folder_path.mkdir(parents=True, exist_ok=True)
        result_file_name = folder_path / ('DSHPSO_F%d_D%d_types%d_%d_%d_result.txt' % (self.func_num, self.dim, self.types[0], self.types[1], self.types[2]))
        time_file_name = folder_path / ('DSHPSO_F%d_D%d_types%d_%d_%d_time.txt' % (self.func_num, self.dim, self.types[0], self.types[1], self.types[2]))
        result_file = open(result_file_name, 'w')
        time_file = open(time_file_name, 'w')
        return (result_file, time_file)

def edge_init(res):
    global EDGE_DICT
    rank, func_num, dim, types, datano = (res['rank'], res['func_num'], res['dim'], res['types'], res['datano'])
    reset = res['reset']
    if not reset:
        EDGE_DICT[rank] = Edge_Edge(rank, func_num, dim, types[-1], datano[rank - 1])
    EDGE_DICT[rank].prepare()
    data_dict = {'lb': EDGE_DICT[rank].f_sub.lb.tolist(), 'ub': EDGE_DICT[rank].f_sub.ub.tolist(), 'gmodel': EDGE_DICT[rank].gmodel.export_model_dict(), 'gerror': EDGE_DICT[rank].gerror}
    return data_dict

def edge_update(res):
    global EDGE_DICT
    rank, FX = (res['rank'], res['FX'])
    gbestY, gmodel, gerror, endflag = EDGE_DICT[rank].update(np.array(FX))
    data_dict = {'gbestY': gbestY, 'gmodel': gmodel.export_model_dict(), 'gerror': gerror, 'endflag': endflag}
    return data_dict

def edge_best(res):
    global EDGE_DICT
    rank = res['rank']
    gbestX = EDGE_DICT[rank].gbestX
    data_dict = {'bestX': gbestX.tolist()}
    return data_dict


def close_edges():
    """Release process-local edge state and open result handles."""
    global EDGE_DICT
    for edge in EDGE_DICT.values():
        edge.close()
    EDGE_DICT = {}

def run_internal(func_num, mod=None, d=10, r=10, edge_count=3):
    """Run the internal three-edge implementation for one function."""
    if mod is None or mod == 'iid':
        print(f'[func_num:{func_num}. IID]')
        dshpso_iid = DSHPSO(func_num=func_num, dim=d, types=[1] * edge_count, datano=list(range(edge_count)), total_run=r)
        dshpso_iid.prepare(edge_count)
        dshpso_iid.exec(edge_count)
    if mod is None or mod == 'non-iid':
        print(f'[func_num:{func_num}. non-IID]')
        dshpso_non_iid = DSHPSO(func_num=func_num, dim=d, types=[2] * edge_count, datano=list(range(edge_count)), total_run=r)
        dshpso_non_iid.prepare(edge_count)
        dshpso_non_iid.exec(edge_count)
