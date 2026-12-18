import jax
import numpy as np
import jax.numpy as jnp
import optax

from jax.scipy.ndimage import map_coordinates
from srl_repo_funcs import interp_two_point_nonuniform, find_clearing_point
from _aux import compute_Z

##################################
# SETUP GRIDS INITIALIZED AT DSS #
##################################

def setup_grids(self):

    setup_policy(self)
    setup_opt_state(self)

def DSS_interp(par, DSS):

    m_DSS = DSS['m_endo'] # (N_z,N_m)
    c_DSS = DSS['c_endo'] # (N_z,N_m)

    z_policies_DSS = []
    for i_z in range(par['N_z']):

        # compute cash-on-hand when having a,Y,B,B for specific z
        m_z_DSS = par['m_grid'][:,i_z] # (N_a,N_Y,N_B,N_B)

        # interpolate consumption to model grids, add z-dim and add to list
        c_z_DSS = jnp.interp(m_z_DSS, m_DSS[i_z], c_DSS[i_z]) # (N_a,N_Y,N_B,N_B)
        c_z_DSS = c_z_DSS[:, None, :, :, :] # (N_a,N_z,N_Y,N_B,N_B)
        z_policies_DSS.append(c_z_DSS)

    # construct array of c and c_shares in DSS
    c_DSS = jnp.concatenate(z_policies_DSS, axis=1)

    return c_DSS

def setup_policy(self):

    device = self.device
    dtype = self.dtype

    par = self.par
    train = self.train
    DSS = self.DSS

    if train['parametrize_m_z']:

        # compute DSS mpcs
        c_diffs_DSS = jnp.diff(DSS['c_exo'].T, axis=0) # (N_a-1, N_z)
        m_diffs_DSS = jnp.diff(par['m_grid_exo'], axis=0) # (N_a-1, N_z)
        mpcs_DSS = jnp.clip(c_diffs_DSS/m_diffs_DSS, 1e-3, 1-1e-3) # (N_a-1, N_z)

        # compute sigmoid inverse
        policy_nonexpanded = mpcs_DSS #jnp.log(mpcs_DSS/(1-mpcs_DSS)) # (N_a-1, N_z)

        # expand to grid-dimensions
        policy = jnp.broadcast_to(
            policy_nonexpanded[:, :, None, None, None],
            (par['N_a']-1, par['N_z'], par['N_Y'], par['N_B'], par['N_B'])
        )  # (N_a-1, N_z, N_Y, N_B, N_B)

    else:

        c_DSS = DSS_interp(par, DSS) # (N_a,N_z,N_Y,N_B,N_B)

        c_shares_DSS = jnp.clip(c_DSS / par['m_grid'], train['policy_min'], train['policy_max'])

        # compute first_col as consumption rate
        first_col = c_shares_DSS[0] # (1,N_z,N_Y,N_B,N_B)

        # compute diff in c along a-dim and unpack diff in m
        c_diff_DSS = jnp.diff(c_DSS, axis=0) # (N_a-1,N_z,N_Y,N_B,N_B)
        m_diff = par['m_grid_diff'] # (N_a-1,N_z,N_Y,N_B,N_B)

        # compute mpcs
        mpcs = jnp.clip(c_diff_DSS/m_diff, 1e-3, 1-1e-3) # (N_a-1,N_z,N_Y,N_B,N_B)

        # compute coeffs: mpc = exp(-coef) <-> coef = -log(mpc)
        #coefs = -jnp.log(mpcs) # (N_a-1,N_z,N_Y,N_B,N_B)

        # compute diff cols by inverse softplus: coef = softplus(diff_col) = log(1+exp(diff_col)) <-> diff_col = log(exp(coef)-1)
        diff_col = jnp.log(mpcs/(1-mpcs)) #jnp.log(jnp.exp(coefs)-1)

        policy = {
            'first_col' : first_col,
            'diff_col' : diff_col
        }

    self.policy = policy

def setup_opt_state(self):

    train = self.train
    policy = self.policy

    self.lr_scheudler = optax.exponential_decay(train['lr_grids'], train['episodes'], train['lr_decay_grids'], train['lr_start_decay_grids'])

    self.opt = optax.chain(optax.clip_by_global_norm(train['grad_clip_grids']), optax.adam(self.lr_scheudler, b1=0.9, b2=0.999))

    self.opt_state = self.opt.init(policy)

##################################
# EVAL GRIDS AND MARKET CLEARING #
##################################

def cinterp(par, c, states_tilde):

    """c (N_a,N_z,N_Y,N_B,N_B) -> (J,) for given (Y, Blag, B)."""

    Y, Blag, B = states_tilde

    N_a = par['N_a']
    N_z = par['N_z']

    # interpolation weights and nodes
    iY0, iY1, wY0, wY1 = interp_two_point_nonuniform(Y,    par['Y_grid'])
    iL0, iL1, wL0, wL1 = interp_two_point_nonuniform(Blag, par['B_grid'])
    iB0, iB1, wB0, wB1 = interp_two_point_nonuniform(B,    par['B_grid'])

    c_interp = (wY0*wL0*wB0*c[:, :, iY0, iL0, iB0]
        + wY0*wL0*wB1*c[:, :, iY0, iL0, iB1]
        + wY0*wL1*wB0*c[:, :, iY0, iL1, iB0]
        + wY0*wL1*wB1*c[:, :, iY0, iL1, iB1]
        + wY1*wL0*wB0*c[:, :, iY1, iL0, iB0]
        + wY1*wL0*wB1*c[:, :, iY1, iL0, iB1]
        + wY1*wL1*wB0*c[:, :, iY1, iL1, iB0]
        + wY1*wL1*wB1*c[:, :, iY1, iL1, iB1])      # (N_a, N_z)

    return c_interp

def eval_grids(par, train, policy, states_tilde):

    Y, Blag_t, B_t = states_tilde
    Z = compute_Z(par, Y, Blag_t, B_t)

    if train['parametrize_m_z']:

        # unpack consumption in known state, which are always borrowing constrained
        m0 = jnp.broadcast_to(
            par['m_grid_exo'][0, :, None, None, None],
            (par['N_z'], par['N_Y'], par['N_B'], par['N_B'])
        )  # (N_z, N_Y, N_B, N_B)
        
        c0 = m0[None,:] # (1,N_z,N_Y,N_B,N_B)

        # unpack diffs and mpcs on exogenous grid
        m_diff = par['m_grid_diff_exo'] # (N_a-1,N_z,N_Y,N_B,N_B)
        mpcs = policy #jax.nn.sigmoid(policy) # (N_a-1,N_z,N_Y,N_B,N_B)

        # compute consumption from increments
        c_inc = jnp.cumsum(m_diff[:,:,None,None,None]*mpcs, axis=0) # (N_a-1,N_z,N_Y,N_B,N_B)

        # compute consumption, tied to exogenous m-grid
        m_exo = par['m_grid_exo']
        c_exo = jnp.concatenate([c0, c0 + c_inc], axis=0) # (N_a,N_z,N_Y,N_B,N_B)

        # interpolate out Y, Blag, B to construct world-specific consumption function
        c_exo_reduced = cinterp(par, c_exo, states_tilde) # (N_a,N_z)
        
        # compute endogenous m, tied to exogenous a_grid and z_grid
        m_endo = (1+par['r_DSS'])*par['a_grid'][:,None] + Z*par['z_grid'][None,:] # (N_a,N_z)

        # interpolate
        c_endo = jax.vmap(jnp.interp, in_axes=(1, None, 1), out_axes=1)(m_endo, m_exo[:,0], c_exo_reduced)

        return c_endo, m_endo

    else:

        # 1. CONSTRUCT C-OPERATOR
        first_col = policy['first_col']
        diff_col = policy['diff_col']

        # first col is consumption rates
        c0 = first_col*par['m_grid'][0][None,:,:,:,:] # (1,N_z,N_Y,N_B,N_B)

        # do softmax to get non-negative coeffs for all other cols
        mpcs = jax.nn.sigmoid(diff_col) #jax.nn.softplus(diff_col) # (N_a-1,N_z,N_Y,N_B,N_B), (-infty,infty) -> (0,infty)

        # get mpcs
        #mpcs = jnp.exp(-coefs) # (N_a-1,N_z,N_Y,N_B,N_B), (0,infty) -> (0,1)
        
        # compute increments in consumption along a-dim
        c_increments = mpcs*par['m_grid_diff']

        # cummulative sum over a-dim
        c_grids = jnp.cumsum(jnp.concatenate([c0, c_increments], axis=0), axis=0)

        # 2. INTERPOLATE C-OPERATOR
        c = cinterp(par, c_grids, states_tilde)

        # 3. COMPUTE CASH-ON-HAND
        m = (1+par['r_DSS'])*par['a_grid'][:,None] + par['z_grid'][None,:]*Z

        return c, m

def do_market_clearing_grids(par, train, grids, Blag_t, B_t, D_t):
    
    a_grid = par['a_grid']
    z_grid = par['z_grid']
    Y_grid = par['Y_grid']
    r_DSS = par['r_DSS']
    J = par['J']
    N_Y = par['N_Y']

    # stop gradient
    grids = jax.lax.stop_gradient(grids)

    # evalute consumption
    prep_states = jnp.stack(jnp.broadcast_arrays(Y_grid, Blag_t, B_t), axis=-1)
    c_Y, m_Y = jax.vmap(eval_grids, in_axes=(None, None, None, 0))(par, train, grids, prep_states) # (N_Y, N_a, N_z)

    # compute policies for each Y given B and B_lag
    a_Y = (m_Y - c_Y).reshape(N_Y,J) # (N_Y,J)

    # compute agg demand curve
    demand_Y = jnp.sum(a_Y*D_t[None,:], axis=-1) # (N_Y)

    # find clearing point
    Yi_lo, Yi_hi, Yw_lo, Yw_hi = find_clearing_point(B_t, demand_Y)
    Y = Yw_lo*Y_grid[Yi_lo] + Yw_hi*Y_grid[Yi_hi]

    return Y