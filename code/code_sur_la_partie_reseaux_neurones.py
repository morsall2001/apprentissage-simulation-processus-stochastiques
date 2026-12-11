def simulate_em(b, sigma, x0, T, dt, n_paths, seed=0, domain=None,
                 return_mask=False):
    """Simule n_paths trajectoires de dX = b(X)dt + sigma(X)dW (Euler-Maruyama).

    domain : tuple (lo, hi) optionnel. Les frontières sont traitées comme
    ABSORBANTES, ce qui est le comportement mathématiquement correct lorsque
    sigma s'y annule (cas de la diffusion logistique) : une trajectoire qui les
    atteint y demeure définitivement.

    ATTENTION -- point méthodologique important. Une implémentation par simple
    troncature (np.clip) constituerait une frontière RÉFLÉCHISSANTE : chaque
    tentative de sortie serait repoussée vers l'intérieur, injectant un
    déplacement artificiel. Sur ce modèle, une telle troncature produit une
    dérive empirique de +0.081 près de x=0 (valeur vraie : 0.002) et de -0.076
    près de x=1, et le réseau apprend fidèlement cet artefact de simulation.
    Les incréments postérieurs à l'absorption sont donc exclus des données
    d'entraînement via le masque retourné.

    return_mask : si True, retourne (X, mask) où mask[k, i] vaut True lorsque
    l'incrément du pas i de la trajectoire k relève de la dynamique réelle
    (trajectoire non encore absorbée).
    """
    r = np.random.default_rng(seed)
    n_steps = int(T / dt)
    X = np.zeros((n_paths, n_steps + 1))
    X[:, 0] = x0
    alive = np.ones(n_paths, dtype=bool)
    mask = np.zeros((n_paths, n_steps), dtype=bool)

    for i in range(n_steps):
        mask[:, i] = alive                      # incrément valide si vivant
        Z = r.standard_normal(n_paths)
        nxt = X[:, i] + b(X[:, i]) * dt + sigma(X[:, i]) * np.sqrt(dt) * Z
        if domain is not None:
            lo, hi = domain
            hit_lo, hit_hi = nxt <= lo, nxt >= hi
            nxt = np.where(hit_lo, lo, np.where(hit_hi, hi, nxt))
            alive = alive & ~(hit_lo | hit_hi)  # absorption définitive
        X[:, i + 1] = np.where(mask[:, i], nxt, X[:, i])   # figé si absorbé

    return (X, mask) if return_mask else X


# --- Cas-test 1 : Ornstein-Uhlenbeck ---
# dX = -alpha*X dt + sigma dW. Retour à la moyenne. Loi stationnaire connue :
# N(0, sigma^2/(2*alpha)) -- ce qui permet de VALIDER contre la théorie.
ALPHA, SIGMA_OU = 1.5, 0.8
b_ou = lambda x: -ALPHA * x
sigma_ou = lambda x: SIGMA_OU * np.ones_like(x)
OU_STATIONARY_VAR = SIGMA_OU**2 / (2 * ALPHA)

# --- Cas-test 2 : diffusion logistique ---
# dX = X(1-X) dt + sqrt(X(1-X)) dW. Croissance bornée sur [0,1].

class MLP:
    """Réseau à 1 couche cachée (tanh), optimisé par Adam.
    Utilisé pour deux tâches : (b, sigma) -> n_out=2 ; score -> n_out=1."""

    def __init__(self, n_out, n_hidden=32, seed=0):
        r = np.random.default_rng(seed)
        self.W1 = r.normal(0, 0.6, (1, n_hidden)); self.b1 = np.zeros(n_hidden)
        self.W2 = r.normal(0, 0.6, (n_hidden, n_out)); self.b2 = np.zeros(n_out)
        self._params = ['W1', 'b1', 'W2', 'b2']
        self._m = {p: np.zeros_like(getattr(self, p)) for p in self._params}
        self._v = {p: np.zeros_like(getattr(self, p)) for p in self._params}
        self._t = 0

    def forward(self, x):
        self.x = np.asarray(x, dtype=float).reshape(-1, 1)
        self.z1 = self.x @ self.W1 + self.b1
        self.a1 = np.tanh(self.z1)
        self.out = self.a1 @ self.W2 + self.b2
        return self.out

    def adam_step(self, dout, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        """Rétropropagation + pas d'Adam. dout = dPerte/dSortie, forme (batch, n_out)."""
        n = dout.shape[0]
        dW2 = self.a1.T @ dout / n
        db2 = dout.mean(axis=0)
        da1 = dout @ self.W2.T
        dz1 = da1 * (1 - self.a1 ** 2)          # dérivée de tanh
        dW1 = self.x.T @ dz1 / n
        db1 = dz1.mean(axis=0)
        grads = {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}
        self._t += 1
        for p in self._params:
            g = grads[p]
            self._m[p] = beta1 * self._m[p] + (1 - beta1) * g
            self._v[p] = beta2 * self._v[p] + (1 - beta2) * (g ** 2)
            m_hat = self._m[p] / (1 - beta1 ** self._t)
            v_hat = self._v[p] / (1 - beta2 ** self._t)
            setattr(self, p, getattr(self, p) - lr * m_hat / (np.sqrt(v_hat) + eps))

def build_training_pairs(X, dt, n_samples=5000, seed=0, mask=None):
    """Construit les paires (X_t, dX) à partir des trajectoires.

    mask : tableau booléen (n_paths, n_steps) indiquant les incréments à
    conserver. Sert à écarter les pas postérieurs à l'absorption, qui ne
    relèvent pas de la dynamique~(1) et biaiseraient l'estimation.
    """
    Xt = X[:, :-1]
    dX = X[:, 1:] - X[:, :-1]
    if mask is not None:
        Xt, dX = Xt[mask], dX[mask]
    else:
        Xt, dX = Xt.flatten(), dX.flatten()
    r = np.random.default_rng(seed)
    idx = r.choice(len(Xt), size=min(n_samples, len(Xt)), replace=False)
    return Xt[idx], dX[idx]


def train_drift_diffusion(Xt, dX, dt, n_hidden=32, n_epochs=4000,
                           batch_size=256, lr=0.01, seed=0):
    net = MLP(n_out=2, n_hidden=n_hidden, seed=seed)
    r = np.random.default_rng(seed + 1)
    losses = []
    for _ in range(n_epochs):
        bidx = r.choice(len(Xt), size=batch_size)
        xb, dxb = Xt[bidx], dX[bidx]
        out = net.forward(xb)
        mu, log_var = out[:, 0], out[:, 1]
        var = np.exp(log_var) * dt
        resid = dxb - mu * dt
        losses.append((0.5 * np.log(2 * np.pi * var) + resid**2 / (2 * var)).mean())
        dmu = -(resid / var) * dt                    # dNLL/dmu
        dlogvar = 0.5 - 0.5 * (resid**2) / var       # dNLL/dlogvar
        net.adam_step(np.stack([dmu, dlogvar], axis=1), lr=lr)
    return net, losses

def train_score_model(samples, noise=0.10, n_hidden=32, n_epochs=6000,
                       batch_size=512, lr=0.05, seed=0):
    net = MLP(n_out=1, n_hidden=n_hidden, seed=seed)
    r = np.random.default_rng(seed + 1)
    for _ in range(n_epochs):
        x = samples[r.choice(len(samples), size=batch_size)]
        eps = r.standard_normal(len(x))
        x_tilde = x + noise * eps
        target = -eps / noise
        pred = net.forward(x_tilde).flatten()
        net.adam_step((2 * (pred - target) / len(x)).reshape(-1, 1), lr=lr)
    return net


def langevin_sample(score_net, n_samples, x_init_std, step_size=0.01,
                     n_steps=1500, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(0, x_init_std, n_samples)
    for _ in range(n_steps):
        score = score_net.forward(x).flatten()
        x = x + 0.5 * step_size * score + np.sqrt(step_size) * r.standard_normal(n_samples)
    return x
