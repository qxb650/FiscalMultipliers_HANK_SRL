import jax
import jax.numpy as jnp
from flax import nnx
from srl_repo_funcs import interp_two_point_nonuniform
from _aux import compute_Z
import optax
import optimistix as optx

from grids import DSS_interp, cinterp

##################
# SETUP NN CLASS #
##################

class Policy(nnx.Module):

  # layers should be flax compatible list: syntax for parameter updates in list
  layers: list[nnx.Linear]
  
  def __init__(self, din: int, dout: int, neurons: list, rngs: nnx.Rngs, dtype, device):

    # 1. initialize
    layers = []

    # 2. 1st layer
    layers.append(nnx.Linear(din, neurons[0], rngs=rngs, dtype=dtype, param_dtype=dtype))
    
    # 3. hidden layers
    for layer in range(len(neurons)-1):
      
      layers.append(nnx.Linear(neurons[layer], neurons[layer+1], rngs=rngs, dtype=dtype, param_dtype=dtype))

    # 4. output layer
    layers.append(nnx.Linear(neurons[-1], dout, rngs=rngs, dtype=dtype, param_dtype=dtype))

    # 5. assign to neural network
    self.layers = nnx.List(layers)

  def __call__(self, x: jax.Array):

    # 1. 1st and hiden layers
    for layer in self.layers[:-1]:

      x = nnx.gelu(layer(x))

    # 2. output layer
    z = self.layers[-1](x) 

    out = z #nnx.softplus(z)

    return out

########################
# SETUP IN MODEL CLASS #
########################

def setup_nn(self):

  dtype = self.dtype
  device = self.device

  par = self.par
  train = self.train
  DSS = self.DSS

  # 1. compute in- and output dimensions and retrieve list of neurons
  din = 3 + train['price_lags']
  dout = par['J']
  if train['parametrize_m_z']: dout = par['J'] - par['N_z']
  neurons = train["neurons"]
  
  lr = train["lr_nn"]
  episodes = train["episodes"]
  lr_start_decay = train['lr_start_decay_nn']
  lr_decay = train["lr_decay_nn"]
  warm_up_episodes = train["warm_up_episodes"]

  lr_pre = train["lr_pre"]
  pre_training_episodes = train["pre_training_episodes"]
  lr_pre_decay = train["lr_pre_decay"]

  grad_clip = train["grad_clip_nn"]

  # 2. call policy class
  nn = Policy(din, dout, neurons, rngs=nnx.Rngs(params=0), dtype=dtype, device=device) # last kwarg set seed=0 for bias and weight initialization

  # 3. setup function to make optimizer
  def make_opt(learning_rate):
    tx = optax.chain(optax.clip_by_global_norm(grad_clip),optax.adam(learning_rate=learning_rate))
    return nnx.ModelAndOptimizer(nn, tx)

  # 4. setup function for making optimizer
  lr_scheudler = optax.exponential_decay(lr, episodes, lr_decay, lr_start_decay)
  lr_pre_scheudler = optax.exponential_decay(lr_pre, pre_training_episodes, lr_pre_decay)

  # 5. inject function into nnx
  opt = make_opt(lr_scheudler)
  opt_pre = make_opt(lr_pre_scheudler)

  init_output_from_DSS(par, train, DSS, nn)

  # 6. save in model
  self.policy = nn
  self.opt = opt
  self.opt_pre = opt_pre

def init_output_from_DSS(par, train, DSS, nn, eps=1e-3):
  
  if train['parametrize_m_z']:
    
    # consumption on exogenous m_grid
    c_DSS = DSS['c_exo'].T # (N_a, N_z)
    m_grid = par['m_grid_exo']

    # compute mpc on grid
    mpc = jnp.clip(jnp.diff(c_DSS, axis=0)/jnp.diff(m_grid, axis=0), eps, 1 - eps) # (N_a-1, N_z)

    # compute inverse sigmoid
    mpc_inv_sigmoid = jnp.log(mpc/(1-mpc)) # (N_a-1, N_z)
    mpc_inv_sigmoid = mpc_inv_sigmoid.flatten()

    # set in last layers bias
    last = nn.layers[-1]
    last.bias.value = mpc_inv_sigmoid

  else:

    # compute implied m-grid
    Z = compute_Z(par, 1.0, B, B)
    m = (1 + par['r_DSS'])*par['a_grid'][:, None] + Z*par['z_grid'][None, :]

    # interpolate DSS_policy
    s = jnp.array([par['Y_DSS'], par['B_DSS'], par['B_DSS']])
    c = cinterp(par, c_DSS, s)  # (N_a, N_z)

    # compute mpc on implied m-grid
    mpc_inv_sigmoid = jnp.log(mpc/(1-mpc)) # (N_a-1, N_z)
    mpc_inv_sigmoid = mpc_inv_sigmoid.flatten()

    last = nn.layers[-1]
    last.bias.value = mpc_inv_sigmoid

################
# PRE-TRAINING #
################

def make_pretrain_data(par, train, SSJ, DSS, eps_hist):
    """ eps_hist (N,simT) -> X (N,simT,3) = (Y,B_tilde_lag,B_tilde), c_exo (N,simT,Nz,Nm) """

    # unpack jacobians
    trans_lin = SSJ['trans_lin']
    dc_exo = trans_lin['dc_exo']

    # unpack memory length / length of MA, and simulation length
    T_memory = train['T_pretraining']
    simT = eps_hist.shape[1]

    # index of lags: col is period and row is lag
    lag_idx = jnp.arange(simT)[:,None] - jnp.arange(T_memory)[None,:] # (simT,T_memory)
    
    # shock values
    eps_lagged = eps_hist[:,jnp.maximum(lag_idx,0)] * (lag_idx >= 0)[None] # (N,simT,T_trans)

    # Y and B_tilde: DSS + convolution of IRF deviations
    def conv(var):

        # compute irf in period t for shock s periods ago in period t-s
        irf = trans_lin['B_tilde'][var][:T_memory] - par[f'{var}_DSS'] # (T_trans,)

        # compute convolution, where shock values are multiplied with irf values
        return par[f'{var}_DSS'] + jnp.einsum('its,s->it',eps_lagged,irf)

    Y = conv('Y')
    B_tilde = conv('B')
    B_tilde_lag = jnp.concatenate([jnp.full_like(B_tilde[:,:1],par['B_DSS']),B_tilde[:,:-1]],axis=1)

    # c on exogenous m_grid
    irf_c = dc_exo['B_tilde'][:T_memory]                                           # (T_trans,Nz,Nm)
    c_exo = DSS['c_exo'] + jnp.einsum('wts,szm->wtzm',eps_lagged,irf_c)

    X = jnp.stack([Y,B_tilde_lag,B_tilde],axis=-1)                            # (W,simT,3)

    # discard burnin
    X = X[:, T_memory:]
    c_exo = c_exo[:, T_memory:]

    return X, c_exo

def grad_step_pre_training(par, train, SSJ, DSS, nn, opt_pre, key):

  N = train['N']
  simT_pretraining = train['simT_pretraining']
  trans_lin = SSJ['trans_lin']

  # 1. simulate eps
  _, eps_key = jax.random.split(key)
  eps_hist = train['sigma_eps_B_tilde_train']*jax.random.normal(eps_key, shape=(N, simT_pretraining))
  X, c = make_pretrain_data(par, train, SSJ, DSS, eps_hist)

  # 2. flatten X to (N*(simT-T),3)
  X = X.reshape(-1, X.shape[-1])

  # 3. flatten c to (N*(simT-T),Nz,Nm)
  c = c.reshape(-1, c.shape[2], c.shape[3])

  # 4. transpose c to (N*(simT-T),Nm,Nz)
  c = jnp.transpose(c, (0,2,1))

  # 5. define loss function
  def loss(nn_):
     c_nn, _ = jax.vmap(lambda st: eval_nn(par, train, nn_, st, return_exo=True))(X)

     return jnp.mean((c_nn-c)**2)
  
  loss_value, grad = nnx.value_and_grad(loss)(nn)
  opt_pre.update(grad)

  return loss_value

############################
# EVAL AND MARKET CLEARING #
############################

def scale_states(train, s):

  if len(s) > 3:
    return jnp.concatenate([
        jnp.array([
          (s[0] - train['Y_scale_mu']) / train['Y_scale_sigma'],
        (s[1] - train['B_scale_mu']) / train['B_scale_sigma'],
        (s[2] - train['B_scale_mu']) / train['B_scale_sigma'],
        ]),
        (s[3:] - train['Y_scale_mu']) / train['Y_scale_sigma'],
    ])
  
  else:
    return jnp.stack([
            (s[0] - train['Y_scale_mu']) / train['Y_scale_sigma'],
            (s[1] - train['B_scale_mu']) / train['B_scale_sigma'],
            (s[2] - train['B_scale_mu']) / train['B_scale_sigma']
        ])

def eval_nn(par, train, nn, Y, Blag, B, price_lags, return_exo=False):

  # implied agg. labor income
  Z = compute_Z(par, Y, Blag, B)

  # stack states 
  in_nn = jnp.array([Y, Blag, B])
  in_nn = jnp.concatenate([in_nn, price_lags]) # (3 + price_lags, )
  in_nn = scale_states(train, in_nn)
  
  if train['parametrize_m_z']:
    
    # evaluate network and reshape
    coefs = nn(in_nn) # ((N_a-1)*N_z, )
    coefs = coefs.reshape((par['N_a']-1, par['N_z'])) # (N_a-1, N_z)

    # unpack consumption in known state, which are always borrowing constrained
    m0 = par['m_grid_exo'][0] # (N_z,)
    c0 = m0[None,:] # (1,N_z)

    # unpack diffs and mpcs on exogenous grid
    m_diff = par['m_grid_diff_exo'] # ((N_a-1), N_z)
    mpcs = nnx.sigmoid(coefs) # ((N_a-1), N_z)

    # compute consumption from increments
    c_inc = jnp.cumsum(m_diff*mpcs, axis=0) # ((N_a-1), N_z)

    # compute consumption, tied to exogenous m-grid
    m_exo = par['m_grid_exo']
    c_exo = jnp.concatenate([c0, c0 + c_inc], axis=0) # (N_a, N_z)

    if return_exo:
      return c_exo, m_exo

    # compute endogenous m, tied to exogenous a_grid and z_grid
    m_endo = (1+par['r_DSS'])*par['a_grid'][:,None] + Z*par['z_grid'][None,:] # (N_a,N_z)

    # interpolate
    c_endo = jax.vmap(jnp.interp, in_axes=(1, None, 1), out_axes=1)(m_endo, m_exo[:,0], c_exo)

    return c_endo, m_endo

  else:

    # evalute network and reshape
    coefs = nn(states_tilde_scaled) # (N_a*N_z, )
    coefs = coefs.reshape((par['N_a'], par['N_z'])) # (N_a, N_z)
    
    # compute consumption rates
    s = nnx.sigmoid(coefs) # (N_a, N_z)

    # compute cash-on-hand diffs
    Z = compute_Z(par, Y, Bminus, B) # scalar
    m = (1+par['r_DSS'])*par['a_grid'][:,None] + Z*par['z_grid'][None,:] # (N_a,N_z)
    c = s*m

    return c,m

def do_market_clearing_nn(par, train, nn, Blag_t, B_t, D_t, price_lags_t):

  Y_guess = jnp.mean(jnp.concatenate([jnp.ones(1), price_lags_t]))

  # stop gradient
  nn = jax.lax.stop_gradient(nn)
  
  # define function that computes excess demand for a given Y, given B_lag and B
  def excess_demand(Y,args):

    c_Y, m_Y = eval_nn(par, train, nn, Y, Blag_t, B_t, price_lags_t) # (N_a, N_z)
    
    a_Y = m_Y - c_Y # (Na,Nz)
    a_Y = a_Y.flatten() # (J,)

    demand_Y = jnp.sum(a_Y*D_t)

    return demand_Y - B_t

  # find clearing point
  sol = optx.root_find(excess_demand, optx.Newton(rtol=1e-8, atol=1e-8), y0=jax.lax.stop_gradient(Y_guess), throw=False, args=None, max_steps=1000)
  Y = jnp.clip(sol.value, train['Y_min_nn'], train['Y_max_nn'])
  mkt_cleared = sol.result == optx.RESULTS.successful

  return Y, mkt_cleared