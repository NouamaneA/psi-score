import numpy as np
from psi_score.linalg.psi_solvers import get_psi_score, get_p_q
from typing import Union

class PsiScore:
    """Psi-score of each node of a graph. Influence measure in Online Social Platforms.

    If ``lambdas[i]`` is the same for all ``i`` and ``mus[i]`` is the same for all ``i``, then Psi-score gives the PageRank vector.

    Parameters
    ----------
    solver: str
        * ``'power_psi'``, power iterations for the Psi_score vector.
        * ``'power_nf'``, for each ``i`` it uses power iterations for the vector ``p_i``, the expected probabilities to find a post of origin ``i`` on other users' NewsFeeds.
        * ``'scipy'``, use the linear system solver from the scipy.sparse library.
        * ``'push_nf'``, use push-based method for each vector ``p_i``.
        * ``'push_psi'`` use push-based method for the Psi_score vector.

    max_iter: int, optional
        Maximum number of iterations for Power-Psi and Power-NF, default=500

    tol: float, optional
        Tolerance for the convergence of the algorithms (except for scipy's solver), default=1e-4

    Attributes
    ----------
    scores: np.ndarray
        Psi-score of each node.
    t: float
        Computation time in seconds.
    n_msg: int or None
        Number of messages (or update in the Psi-score vector), ``None`` for the scipy solver.
    n_mult: int or None
        Number of matrix-vector multiplications to reach convergence, ``None`` for the scipy solver.
    n_iter: int or None
        Number of iterations to reach convergence.
    P: dict[np.ndarray] (with ``solver='power_nf'``) or dict[dict] (with ``solver='push_nf'``)
        The ``p_i`` vectors of some chosen ``i`` obtained with the push_nf or the power_nf method
    Q: dict[np.ndarray] (with ``solver='power_nf'``) or dict[dict] (with ``solver='push_nf'``)
        The ``q_i`` vectors of some chosen ``i`` obtained with the push_nf or the power_nf method

    Example
    -------
    >>> from psi_score import PsiScore
    >>> adjacency = {0: [1, 3], 1: [0, 2], 2: [0, 1, 3], 3: [0]}
    >>> lambdas = [0.23, 0.50, 0.86, 0.19]
    >>> mus = [0.42, 0.17, 0.10, 0.37]
    >>> psiscore = PsiScore()
    >>> scores = psiscore.fit_transform(adjacency, lambdas, mus)
    >>> scores
    array([0.21158803, 0.35253745, 0.28798439, 0.14789014])
    >>> np.round(scores, 2)
    array([0.21, 0.35, 0.29, 0.15])

    References
    ----------
    * Giovanidis, A., Baynat, B., Magnien, C., & Vendeville, A. (2021).
      Ranking Online Social Users by Their Influence. IEEE/ACM Transactions on Networking, 29(5), 2198-2214.
      https://doi.org/10.1109/tnet.2021.3085201
    * Arhachoui, N., Bautista, E., Danisch, M., & Giovanidis, A. (2022).
      A Fast Algorithm for Ranking Users by their Influence in Online Social Platforms.
      2022 IEEE/ACM International Conference on Advances in Social Networks Analysis and Mining (ASONAM), 526-533.
      https://doi.org/10.1109/ASONAM55673.2022.10068673
    """

    def __init__(self, solver: str = 'power_psi', max_iter: int = 500, tol: float = 1e-4):
        super(PsiScore, self).__init__()
        self.solver = solver
        self.max_iter = max_iter
        self.tol = tol
        self.scores = None
        self.time = None
        self.n_msg = None
        self.n_mult = None
        self.n_iter = None
        self.P = None
        self.Q = None

    def fit(self, adjacency: dict[list], lambdas: Union[list, np.ndarray], mus: Union[list, np.ndarray],
            ps: list[int] =[], qs: list[int] =[]) -> 'PsiScore':
        """Fit algorithm.

        Parameters
        ----------
        adjacency:
            Adjacency list of the graph where edges go from followers to leaders.
        lambdas:
            Posting activity of each node.
        mus:
            Re-posting activity of each node.
        ps: list
            List of nodes ``i`` for which we want to have the ``p_i`` with the push_nf and power_nf methods
        qs: list
            List of nodes ``i`` for which we want to have the ``q_i`` with the push_nf and power_nf methods
        """
        if self.solver == 'scipy':
            self.scores, self.time = get_psi_score(adjacency, lambdas, mus, max_iter=self.max_iter, solver=self.solver, tol=self.tol)
        elif self.solver == 'push_nf':
            self.scores, self.time, self.n_msg, self.n_iter, self.P, self.Q = get_psi_score(adjacency, lambdas, mus, max_iter=self.max_iter, solver=self.solver, tol=self.tol, ps=ps, qs=qs)
        elif self.solver == 'power_nf':
            self.scores, self.time, self.n_msg, self.n_mult, self.n_iter, self.P, self.Q = get_psi_score(adjacency, lambdas, mus, max_iter=self.max_iter, solver=self.solver, tol=self.tol, ps=ps, qs=qs)
        elif self.solver == 'power_psi':
            self.scores, self.time, self.n_msg, self.n_mult, self.n_iter = get_psi_score(adjacency, lambdas, mus, max_iter=self.max_iter, solver=self.solver, tol=self.tol)
        elif self.solver == 'push_psi':
            self.scores, self.time, self.n_msg, self.n_iter = get_psi_score(adjacency, lambdas, mus, max_iter=self.max_iter, solver=self.solver, tol=self.tol)
        else:
            raise ValueError('Unknown solver.')
        return self

    def fit_p_q(self, adjacency: dict[list], lambdas: Union[list, np.ndarray], mus: Union[list, np.ndarray],
                ps: list[int] =[], qs: list[int] =[]) -> 'PsiScore':
        """Fit ``p_i``/``q_i`` for a chosen list of nodes ``i``, without computing the full Psi-score vector.

        Only the ``power_nf`` and ``push_nf`` solvers give access to the per-node vectors ``p_i``/``q_i``,
        each of which is computed independently of the others. This is much faster than
        ``fit(..., ps=ps, qs=qs)`` on large graphs, which still computes every node's ``p_i``/``q_i``
        to build the Psi-score vector. ``self.scores`` is left to ``None``, since it is not computed here.

        Parameters
        ----------
        adjacency:
            Adjacency list of the graph where edges go from followers to leaders.
        lambdas:
            Posting activity of each node.
        mus:
            Re-posting activity of each node.
        ps: list
            List of nodes ``i`` for which we want the ``p_i`` vector.
        qs: list
            List of nodes ``i`` for which we want the ``q_i`` vector.
        """
        if self.solver == 'power_nf':
            self.P, self.Q, self.time, self.n_msg, self.n_mult, self.n_iter = get_p_q(adjacency, lambdas, mus, ps=ps, qs=qs, max_iter=self.max_iter, tol=self.tol, solver=self.solver)
        elif self.solver == 'push_nf':
            self.P, self.Q, self.time, self.n_msg, self.n_iter = get_p_q(adjacency, lambdas, mus, ps=ps, qs=qs, max_iter=self.max_iter, tol=self.tol, solver=self.solver)
        else:
            raise ValueError("fit_p_q only supports solver='power_nf' or 'push_nf'.")
        return self

    def fit_transform(self, *args, **kwargs) -> np.ndarray:
        """Fit algorithm and return the Psi-score vector.

        Parameters
        ----------
        Same as the ``fit`` method.

        Returns
        -------
        scores: np.ndarray
            Psi-score vector.

        """
        self.fit(*args, **kwargs)
        return self.scores
