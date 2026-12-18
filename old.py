# def do_market_clearing(par, train, cshares, S):

#     N_z = par['N_z']
#     N_Y = par['N_Y']
#     J = par['J']
#     m_grid = par['m_grid']
#     Y_grid = par['Y_grid']
#     eps = 1e-6

#     # unpack state and cshares from policy
#     Bt_lag_indx, Bt_indx, Dt = S
#     Bt = par['B_grid'][Bt_indx]
    
#     # stop gradient to Y-policy given B and B_lag
#     cshares_Y = jax.lax.stop_gradient(cshares[:,:,:,Bt_lag_indx,Bt_indx]).reshape(J,N_Y).T # (N_Y,J)
    
#     # unpack cash-on-hand for each Y given B and B_lag
#     m_Y = m_grid[:,:,:,Bt_lag_indx,Bt_indx].reshape(J,N_Y).T # (N_Y,J)

#     # compute policies for ach Y given B and B_lag
#     c_Y = jnp.clip(cshares_Y*m_Y, eps, m_Y - eps) # (N_Y,J)
#     a_Y = m_Y - c_Y # (N_Y,J)

#     # compute agg demand curve
#     demand_Y = jnp.sum(a_Y*Dt, axis=-1) # (N_Y)

#     # find clearing point
#     Yi_lo, Yi_hi, Yw_lo, Yw_hi = find_clearing_point(Bt, demand_Y)
#     Y = Yw_lo*Y_grid[Yi_lo] + Yw_hi*Y_grid[Yi_hi]

#     # find indices used for policy interpolation over Y
#     c_interp = interp_two_point_nonuniform(Y, Y_grid)

#     return Y, c_interp

# function for each period that builds A, computes U, does market clearing, and samples a next state
# def build_AUS(device, par, train, policy, S, key):

#     N_z = par['N_z']
#     N_Y = par['N_Y']
#     J = par['J']
#     Pi_z = par['Pi_z']

#     eps = 1e-6

#     # grids
#     a_grid = par['a_grid']
#     z_grid = par['z_grid']
    
#     # agg
#     r_DSS = par['r_DSS']

#     # unpack state and cshares from policy
#     Bt_lag_indx, Bt_indx, Dt = S
#     Bt = par['B_grid'][Bt_indx]
#     Bt_lag = par['B_grid'][Bt_lag_indx]
#     cshares = from_diff_to_cshare(par, train, policy)

#     # market clearing step
#     Y, c_interp = do_market_clearing(par, train, cshares, S)

#     Z = compute_Z(par, Y, Bt_lag, Bt)

#     def build_row(idx):
        
#         # a-index changes slowest -> find by floor division with number of z-gridpoints
#         a_idx = idx // N_z

#         # # z-index changes fastest -> find as remainder from divison
#         z_idx = idx % N_z

#         # compute policy by interpolating over Y-dimension
#         c_Yi_lo, c_Yi_hi, c_Yw_lo, c_Yw_hi = c_interp
#         c_indx_lo = (a_idx,z_idx,c_Yi_lo,Bt_lag_indx,Bt_indx)
#         c_indx_hi = (a_idx,z_idx,c_Yi_hi,Bt_lag_indx,Bt_indx)
#         cshare = c_Yw_lo*cshares[c_indx_lo] + c_Yw_hi*cshares[c_indx_hi]

#         # cash-on-hand
#         m = (1+r_DSS)*a_grid[a_idx] + z_grid[z_idx]*Z

#         # compute consumption
#         c = jnp.clip(cshare*m, eps, m - eps)

#         # compute utility
#         u = utility(c)

#         # compute next-period assets
#         a_next = m - c

#         # get interpolation values and weights
#         ai_lo, ai_hi, aw_lo, aw_hi = interp_two_point_nonuniform(a_next, a_grid)

#         # possible destinations in common grid
#         dest_lo = ai_lo*N_z + jnp.arange(N_z, device=device, dtype=jnp.int32)
#         dest_hi = ai_hi*N_z + jnp.arange(N_z, device=device, dtype=jnp.int32)
#         cols = jnp.concatenate([dest_lo, dest_hi])

#         # point of departure in common grid
#         rows = jnp.full((2 * N_z,), idx, device=device, dtype=jnp.int32)

#         # probability mass assigned to each row, col
#         vals = jnp.concatenate([aw_lo * Pi_z[z_idx], aw_hi * Pi_z[z_idx]])

#         return (rows, cols, vals), u #row, u
    
#     # map over grid-dimension
#     A, U = jax.vmap(build_row)(jnp.arange(J, device=device, dtype=jnp.int32))

#     # next period state
#     Btplus_lag_indx = Bt_indx
#     key, subkey = jax.random.split(key)
#     Btplus_indx = jax.random.choice(subkey, par['N_B'], p=par['Pi_B'][Bt_indx])
#     Dtplus_graded = apply_A_T(A, Dt) # gradient is in A -> now in D
#     Dtplus = jax.lax.stop_gradient(Dtplus_graded/jnp.sum(Dtplus_graded,keepdims=True))
#     S = (Btplus_lag_indx, Btplus_indx, Dtplus)

#     return A, U, S, Y

# ######################
# # PERIOD T FUNCTIONS #
# ######################

# def do_market_clearing(par, train, cshares_Binterps, Bst, Dt):

#     N_z = par['N_z']
#     N_Y = par['N_Y']
#     J = par['J']
#     m_grid = par['m_grid']
#     a_grid = par['a_grid']
#     z_grid = par['z_grid']
#     Y_grid = par['Y_grid']
#     r_DSS = par['r_DSS']

#     eps = 1e-6

#     # unpack state and cshares from policy
#     Bt_lag, Bt = Bst
    
#     # stop gradient to Y-policy given B and B_lag
#     cshares_Y = jax.lax.stop_gradient(cshares_Binterps).reshape(J,N_Y).T # (N_Y,J)
    
#     # unpack cash-on-hand for each Y given B and B_lag
#     Z_Y = compute_Z(par, Y_grid, Bt_lag, Bt) # (N_Y,)
#     m_Y = (1+r_DSS)*a_grid[:,None,None] + z_grid[None,:,None]*Z_Y[None,None,:] # (Na,Nz,NY)
#     m_Y = m_Y.reshape(J,N_Y).T # (N_Y,J)

#     # compute policies for each Y given B and B_lag
#     c_Y = jnp.clip(cshares_Y*m_Y, eps, m_Y - eps) # (N_Y,J)
#     a_Y = m_Y - c_Y # (N_Y,J)

#     # compute agg demand curve
#     demand_Y = jnp.sum(a_Y*Dt, axis=-1) # (N_Y)

#     # find clearing point
#     Yi_lo, Yi_hi, Yw_lo, Yw_hi = find_clearing_point(Bt, demand_Y)
#     Y = Yw_lo*Y_grid[Yi_lo] + Yw_hi*Y_grid[Yi_hi]

#     # find indices used for policy interpolation over Y
#     c_interp = interp_two_point_nonuniform(Y, Y_grid)

#     return Y, c_interp

# def build_AUB(device, dtype, par, train, policy, Bst, Dt, sigma_eps_B_tilde, key):

#     N_z = par['N_z']
#     N_Y = par['N_Y']
#     J = par['J']
#     Pi_z = par['Pi_z']

#     eps = 1e-6

#     # grids
#     a_grid = par['a_grid']
#     z_grid = par['z_grid']
#     B_grid = par['B_grid']
#     B_DSS = par['B_DSS']
    
#     # agg
#     r_DSS = par['r_DSS']

#     # unpack state and cshares from policy
#     Bt_lag, Bt = Bst
#     cshares = from_diff_to_cshare(par, train, policy) # (Na,Nz,NY,NB,NB)

#     # interpolate over (B_lag, B) dimensions
#     B_indx_lo, B_indx_hi, B_w_lo, B_w_hi = interp_two_point_nonuniform(Bt, B_grid)
#     Blag_indx_lo, Blag_indx_hi, Blag_w_lo, Blag_w_hi = interp_two_point_nonuniform(Bt_lag, B_grid)
#     cshares_Binterps = (Blag_w_lo*B_w_lo*cshares[..., Blag_indx_lo, B_indx_lo]
#                         + Blag_w_lo*B_w_hi*cshares[..., Blag_indx_lo, B_indx_hi]
#                         + Blag_w_hi*B_w_lo*cshares[..., Blag_indx_hi, B_indx_lo]
#                         + Blag_w_hi*B_w_hi*cshares[..., Blag_indx_hi, B_indx_hi])

#     # market clearing step
#     Y, c_interp = do_market_clearing(par, train, cshares_Binterps, Bst, Dt)

#     Z = compute_Z(par, Y, Bt_lag, Bt)

#     def build_row(idx):
        
#         # a-index changes slowest -> find by floor division with number of z-gridpoints
#         a_idx = idx // N_z

#         # # z-index changes fastest -> find as remainder from divison
#         z_idx = idx % N_z

#         # compute policy by interpolating over Y-dimension
#         c_Yi_lo, c_Yi_hi, c_Yw_lo, c_Yw_hi = c_interp
#         c_indx_lo = (a_idx,z_idx,c_Yi_lo)
#         c_indx_hi = (a_idx,z_idx,c_Yi_hi)
#         cshare = c_Yw_lo*cshares_Binterps[c_indx_lo] + c_Yw_hi*cshares_Binterps[c_indx_hi]

#         # cash-on-hand
#         m = (1+r_DSS)*a_grid[a_idx] + z_grid[z_idx]*Z

#         # compute consumption
#         c = jnp.clip(cshare*m, eps, m - eps)

#         # compute utility
#         u = utility(c)

#         # compute next-period assets
#         a_next = m - c

#         # get interpolation values and weights
#         ai_lo, ai_hi, aw_lo, aw_hi = interp_two_point_nonuniform(a_next, a_grid)

#         # possible destinations in common grid
#         dest_lo = ai_lo*N_z + jnp.arange(N_z, device=device, dtype=jnp.int32)
#         dest_hi = ai_hi*N_z + jnp.arange(N_z, device=device, dtype=jnp.int32)
#         cols = jnp.concatenate([dest_lo, dest_hi])

#         # point of departure in common grid
#         rows = jnp.full((2 * N_z,), idx, device=device, dtype=jnp.int32)

#         # probability mass assigned to each row, col
#         vals = jnp.concatenate([aw_lo * Pi_z[z_idx], aw_hi * Pi_z[z_idx]])

#         return (rows, cols, vals), u #row, u
    
#     # map over grid-dimension
#     A, U = jax.vmap(build_row)(jnp.arange(J, device=device, dtype=jnp.int32))

#     # next period state
#     Btplus_lag = Bt
#     Btplus = next_period_B(device, dtype, par, Btplus_lag, sigma_eps_B_tilde, key)
    
#     Bs = (Btplus_lag, Btplus)

#     return A, U, Bs, Y

   # def sim_1path(key, D0, Bs0):

   #    def body(carry, t):
         
   #       # unpack weighting distribution, last period states and key
   #       dt, Bst, Dt, key = carry

   #       # add utility for the period
   #       key_next, subkey = jax.random.split(key)
   #       At, Ut, Bstplus, Yt = build_AUB(device, dtype, par, train, policy, Bst, Dt, subkey, graded=True)

   #       Ut_w = scale*(beta**t)*jnp.sum(dt*Ut)

   #       # update d
   #       dtplus = apply_A_T(At, dt)

   #       # update D
   #       Dtplus_graded = apply_A_T(At, Dt) # gradient is in A -> now in D
   #       Dtplus_graded_normed = Dtplus_graded/jnp.sum(Dtplus_graded,keepdims=True)
   #       Dtplus = jax.lax.stop_gradient(Dtplus_graded_normed)

   #       return (dtplus, Bstplus, Dtplus, key_next), (Ut_w, Yt)

   #    # initialize weighting distribution uniform
   #    d0 = jnp.ones((J,), device=device, dtype=dtype)/J

   #    # initialize Bs from ergodic
   #    # key, subkey = jax.random.split(key)
   #    #Bs0 = draw_Bs(device, dtype, par, subkey)

   #    # scan over all periods
   #    key, subkey = jax.random.split(key)
   #    (_, _, DT, _), (alltU, alltY) = jax.lax.scan(body, (d0, Bs0, D0, subkey), jnp.arange(T))
   #    return alltU.sum(), DT, alltY

   # # add penalty to U for non-monotonicity in asset dimension of policy
   # penalty = penalize(par, train, policy)
   
   # # vmap over keys and D0 dimension simultaneously
   # keys = jax.random.split(key, N) # (N,)
   # alltallworldsU, allworldsDT, alltallworldsY = jax.vmap(sim_1path, in_axes=(0,0,0))(keys, D0, Bs0) # (N,)

   # obj = -(alltallworldsU.mean()+penalty)

   # return obj, (allworldsDT, alltallworldsY)

# # function that spans over the time-dimension
# def sim_Tperiods(device, dtype, par, train, policy, Bs0, D0, T, key):

#    J = par['J']
#    N = train['N']

#    def sim_1path(key, Bs0, D0):

#       def body(carry, t):
         
#          # unpack weighting distribution, last period states and key
#          Bst, Dt, key = carry

#          # add utility for the period
#          key_next, subkey = jax.random.split(key)
#          At, _, Bstplus, Yt = build_AUB(device, dtype, par, train, policy, Bst, Dt, subkey, graded=False)

#          # update D
#          Dtplus_graded = apply_A_T(At, Dt) # gradient is in A -> now in D
#          Dtplus = Dtplus_graded/jnp.sum(Dtplus_graded,keepdims=True)

#          return (Bstplus, Dtplus, key_next), (Yt)

#       # scan over all periods
#       key, subkey = jax.random.split(key)
#       (BsT, DT, _), (alltY) = jax.lax.scan(body, (Bs0, D0, subkey), jnp.arange(T))
#       return BsT, DT, alltY

#    # vmap over keys and D0 dimension simultaneously
#    keys = jax.random.split(key, N) # (N,)
#    allworldsBsT, allworldsDT, _ = jax.vmap(sim_1path, in_axes=(0,0,0))(keys, Bs0, D0) # (N,)

#    return allworldsBsT, allworldsDT


#         par['Pi_B'] = jnp.asarray(Pi_B, dtype=dtype, device=device)
#        par['B_ergodic'] = jnp.asarray(B_ergodic, dtype=dtype, device=device)
# par['B_DSS_indx'] = int(par['N_B'] // 2)

#        par['Pi_z'] = jnp.asarray(Pi_z, dtype=dtype, device=device)
#       par['z_ergodic'] = jnp.asarray(z_ergodic, dtype=dtype, device=device)

# sim_Tperiods(device, dtype, par, train, policy, T, N, Bs0, D0, sigma_eps_B_tilde, subkey)

# import jax.scipy
# from consav.markov import rouwenhorst, tauchen

# N_B = 15

# par = model.par

# loc = par['B_DSS']
# scale = par['sigma_eps_B_tilde']/jnp.sqrt(1-model.par['rho_B']**2)

# x_ = jnp.linspace(0.0001,0.9999,N_B)
# B_new = jax.scipy.stats.norm.ppf(x_, loc=loc, scale=scale)

# B_old, _ , _, _ , _ = rouwenhorst((1-par['rho_B'])*par['B_DSS'], par['rho_B'], model.train['sigma_eps_B_tilde_train'], n=N_B)
# B_old_t, _ , _, _ , _ = tauchen((1-par['rho_B'])*par['B_DSS'], par['rho_B'], par['sigma_eps_B_tilde'], n=N_B)

# plt.scatter(B_old_t, jnp.zeros_like(B_old_t)-3)
# plt.scatter(B_old, jnp.zeros_like(B_old)-2)
# plt.scatter(B_new, jnp.zeros_like(B_new)-1)

# plt.plot(jnp.linspace(0.05, 0.45, 100), jax.scipy.stats.norm.pdf(jnp.linspace(0.05, 0.45, 100), loc=model.par['B_DSS'], scale=0.035/jnp.sqrt(1-model.par['rho_B']**2)))

# plt.scatter(B_old_t, jnp.zeros_like(B_old_t)-3)
# plt.scatter(B_old, jnp.zeros_like(B_old)-2)
# plt.scatter(B_new, jnp.zeros_like(B_new)-1)

# plt.plot(jnp.linspace(0.05, 0.45, 100), jax.scipy.stats.norm.pdf(jnp.linspace(0.05, 0.45, 100), loc=model.par['B_DSS'], scale=0.03/jnp.sqrt(1-model.par['rho_B']**2)))


# from srl_repo_funcs import from_diff_to_cshare

# cshares = from_diff_to_cshare(model.par, model.train, model.policy)

# plt.plot(model.par['m_grid'][:, 3,7,7,7], cshares[:, 3,7,7,7]*model.par['m_grid'][:, 3,7,7,7])

# plt.plot(model.par['m_grid'][:, 3,7,7,7], cshares_DSS[:, 3,7,7,7]*model.par['m_grid'][:, 3,7,7,7], label='DSS')
# plt.legend()

# def do_market_clearing(par, train, cshares_Binterps, Bst, Dt):

#     N_z = par['N_z']
#     N_Y = par['N_Y']
#     J = par['J']
#     m_grid = par['m_grid']
#     a_grid = par['a_grid']
#     z_grid = par['z_grid']
#     Y_grid = par['Y_grid']
#     r_DSS = par['r_DSS']

#     eps = 1e-6

#     # unpack state and cshares from policy
#     Bt_lag, Bt = Bst
    
#     # stop gradient to Y-policy given B and B_lag
#     cshares_Y = jax.lax.stop_gradient(cshares_Binterps).reshape(J,N_Y).T # (N_Y,J)
    
#     # unpack cash-on-hand for each Y given B and B_lag
#     Z_Y = compute_Z(par, Y_grid, Bt_lag, Bt) # (N_Y,)
#     m_Y = (1+r_DSS)*a_grid[:,None,None] + z_grid[None,:,None]*Z_Y[None,None,:] # (Na,Nz,NY)
#     m_Y = m_Y.reshape(J,N_Y).T # (N_Y,J)

#     # compute policies for each Y given B and B_lag
#     c_Y = jnp.clip(cshares_Y*m_Y, eps, m_Y - eps) # (N_Y,J)
#     a_Y = m_Y - c_Y # (N_Y,J)

#     # compute agg demand curve
#     demand_Y = jnp.sum(a_Y*Dt, axis=-1) # (N_Y)

#     # find clearing point
#     Yi_lo, Yi_hi, Yw_lo, Yw_hi = find_clearing_point(Bt, demand_Y)
#     Y = Yw_lo*Y_grid[Yi_lo] + Yw_hi*Y_grid[Yi_hi]

#     # find indices used for policy interpolation over Y
#     c_interp = interp_two_point_nonuniform(Y, Y_grid)

#     return Y, c_interp

# def sample_initial_states(device, dtype, par, train, DSS, key):

#     N = train['N']
#     sigma_eps_B_tilde_train = train['sigma_eps_B_tilde_train']
#     J = par['J']

#     _, B_key, D_key = jax.random.split(key, 3)

#     # sample B
#     subkeys = jax.random.split(B_key, )
#     Bs0 = jax.vmap(draw_Bs, in_axes=(None, None, None, None, 0))(device, dtype, par, sigma_eps_B_tilde_train, subkeys)

#     if train['start_from_DSS']:

#         # carry D from DSS
#         D0 = jnp.repeat(DSS['D_a'].T.flatten()[None,:], N, axis=0)

#     else:

#         # randomize D0
#         subkeys = jax.random.split(D_key, )    
#         D0 = jax.vmap(generate_uniform_m0, in_axes=(0 ,None))(subkeys, J) # (N,J)
    
#     init_states = {
#         'BsT' : Bs0,
#         'DT' : D0
#     }

#     return init_states

# def do_market_clearing(par, train, policy, Bst, Dt):

#     # N_z = par['N_z']
#     # N_Y = par['N_Y']
#     # J = par['J']
#     # m_grid = par['m_grid']
#     # a_grid = par['a_grid']
#     # z_grid = par['z_grid']
#     # Y_grid = par['Y_grid']
#     # r_DSS = par['r_DSS']

#     eps = 1e-6

#     # unpack state and cshares from policy
#     Bt_lag, Bt = Bst
    
#     if train['use_nn']:
#         Y = do_market_clearing_nn(par, train, policy, Bst, Dt)

#     else:
#         do_market_clearing_grids(par, train, policy, Bst, Dt)

#     # else:
#     #     # stop gradient to Y-policy given B and B_lag
#     #     cshares_Y = jax.lax.stop_gradient(cshares_Binterps).reshape(J,N_Y).T # (N_Y,J)

#     #     # unpack cash-on-hand for each Y given B and B_lag
#     #     Z_Y = compute_Z(par, Y_grid, Bt_lag, Bt) # (N_Y,)
#     #     m_Y = (1+r_DSS)*a_grid[:,None,None] + z_grid[None,:,None]*Z_Y[None,None,:] # (Na,Nz,NY)
#     #     m_Y = m_Y.reshape(J,N_Y).T # (N_Y,J)

#     #     # compute policies for each Y given B and B_lag
#     #     c_Y = jnp.clip(cshares_Y*m_Y, eps, m_Y - eps) # (N_Y,J)
#     #     a_Y = m_Y - c_Y # (N_Y,J)

#     #     # compute agg demand curve
#     #     demand_Y = jnp.sum(a_Y*Dt, axis=-1) # (N_Y)

#     #     # find clearing point
#     #     Yi_lo, Yi_hi, Yw_lo, Yw_hi = find_clearing_point(Bt, demand_Y)
#     #     Y = Yw_lo*Y_grid[Yi_lo] + Yw_hi*Y_grid[Yi_hi]

#     #     # find indices used for policy interpolation over Y
#     #     c_interp = interp_two_point_nonuniform(Y, Y_grid)

# #     #     return Y, c_interp

# def neg_lifetime_U(device, dtype, par, train, policy, Bs0, D0, key):

#    T_update = train['T_update']
#    N = train['N']
#    sigma_eps_B_tilde = par['sigma_eps_B_tilde']

#    # simulate
#    out_sim = sim_Tperiods(device, dtype, par, train, policy, T_update, N, Bs0, D0, sigma_eps_B_tilde, key)

#    # unpack U
#    U_w = out_sim['U_w']
#    U_w_MC = U_w.mean()

#    # add penalty to U for non-monotonicity in asset dimension of policy
#    #penalty = penalize(par, train, policy)

#    # construct objective
#    negU = -(U_w_MC) #+penalty)

#    # unpack final states
#    BsT = out_sim['BsT']
#    DT = out_sim['DT']
#    final_states = {
#       'BsT' : BsT,
#       'DT' : DT
#    }

#    # unpack info about simulation
#    Y_info = {
#       'Y_mean' : out_sim['Y'].mean(),
#       'Y_low_bound_share' : jnp.sum(jnp.isclose(out_sim['Y'], par['Y_min'])),
#       'Y_high_bound_share' : jnp.sum(jnp.isclose(out_sim['Y'], par['Y_max'])),
#       'Y_min' : jnp.min(out_sim['Y']),
#       'Y_max' : jnp.max(out_sim['Y'])
#    }

#    return negU, (Y_info, final_states)

   # # pre-train
   # if train['use_nn']:

   #    c_DSS = DSS_interp(model)

   #    grad_step_pre_training_jitted = jit(lambda policy, opt_pre: grad_step_pre_training(par, train, policy, opt_pre, c_DSS))

   #    for pre_training_episode in range(pre_training_episodes):
   #       key, subkey = jax.random.split(key)
   #       loss_value = grad_step_pre_training(par, train, policy, opt_pre, c_DSS, key)
   #       print(f'pre-training episode = {pre_training_episode}\tloss value = {loss_value:.6f}')


#
   #  def build_row(idx):
        
   #      # a-index changes slowest -> find by floor division with number of z-gridpoints
   #      a_idx = idx // N_z

   #      # # z-index changes fastest -> find as remainder from divison
   #      z_idx = idx % N_z

   #      # compute policy by interpolating over Y-dimension
   #      c_ = cidio_t[a_idx,z_idx]
   #      m_ = midio_t[a_idx,z_idx]

   #      # compute utility
   #      u = utility(c_)

   #      # compute next-period assets
   #      a_next = m_ - c_

   #      # get interpolation values and weights
   #      ai_lo, ai_hi, aw_lo, aw_hi = interp_two_point_nonuniform(a_next, a_grid)

   #      # possible destinations in common grid
   #      dest_lo = ai_lo*N_z + jnp.arange(N_z, device=device, dtype=jnp.int32)
   #      dest_hi = ai_hi*N_z + jnp.arange(N_z, device=device, dtype=jnp.int32)
   #      cols = jnp.concatenate([dest_lo, dest_hi])

   #      # point of departure in common grid
   #      rows = jnp.full((2 * N_z,), idx, device=device, dtype=jnp.int32)

   #      # probability mass assigned to each row, col
   #      vals = jnp.concatenate([aw_lo * Pi_z[z_idx], aw_hi * Pi_z[z_idx]])

   #      return (rows, cols, vals), u #row, u

# def sample_states_warmup(device, dtype, par, train, DSS, key, N=None, sigma_eps_B_tilde=None, do_antithetic=None):

#     # 1. unpack if used in validation data sampling
#     N = train['N'] if N is None else N
#     sigma_eps_B_tilde = train['sigma_eps_B_tilde_train'] if sigma_eps_B_tilde is None else sigma_eps_B_tilde
#     do_antithetic = train['do_antithetic'] if do_antithetic is None else do_antithetic

#     # 2. unpack
#     T_update = train['T_update']
#     do_antithetic = train['do_antithetic']

#     # 3. split keys for B ergodic and eps_seq
#     key_Bs, key_update = jax.random.split(key, 2)

#     # 4. draw Bs from ergodic
#     Blag_0, B_0 = draw_Bs_ergodic(dtype, par, key_Bs, N, sigma_eps_B_tilde, do_antithetic)

#     # 5. initialize D from DSS
#     D_0 = jnp.repeat(DSS['D_a'].T.flatten()[None,:], N, axis=0)

#     # 6. draw eps sequence
#     eps_seq = draw_eps_seq(dtype, key_update, N, T_update, sigma_eps_B_tilde, do_antithetic)

#     # gather in dict
#     init_states_update = {
#         'Blag_0' : Blag_0,
#         'B_0' : B_0,
#         'D_0' : D_0,
#         'eps_seq' : eps_seq
#     }

#     return init_states_update

# def draw_validation_data(device, dtype, par, train, DSS, key):
   
#     T_update = train['T_update']
#     N_validate = train['N_validate']
#     sigma_eps_B_tilde_validate = train['sigma_eps_B_tilde_validate']

#     # draw initial Bs
#     out_ = sample_states_warmup(device, dtype, par, train, DSS, key, N=N_validate, sigma_eps_B_tilde=sigma_eps_B_tilde_validate, do_antithetic=False)

#     Blag_0 = out_['Blag_0']
#     B_0 = out_['B_0']
#     D_0 = out_['D_0']
#     eps_seq = out_['eps_seq']

#     # gather in dict
#     validate_data = {
#         'Blag_0' : Blag_0,
#         'B_0' : B_0,
#         'D_0' : D_0,
#         'eps_seq' : eps_seq
#     }

#     return validate_data


# def grad_step_pre_training(par, train, nn, opt_pre, c_DSS, key):

#   N = train['N']
#   N_a = par['N_a']
#   N_z = par['N_z']

#   # draw states_tilde uniform over all allowed values
#   _, Y_key, Blag_key, B_key = jax.random.split(key, 4)  
#   Y = jax.random.uniform(Y_key, shape=(N,1), minval=par['Y_min'], maxval=par['Y_max'])
#   Blag = jax.random.uniform(Blag_key, shape=(N,1), minval=par['B_min'], maxval=par['B_max'])
#   B = jax.random.uniform(B_key, shape=(N,1), minval=par['B_min'], maxval=par['B_max'])
#   states_tilde = jnp.concat([Y, Blag, B], axis=-1)

#   # define loss and difference between C_DSS and nn-predicted
#   def loss(nn):

#     c_target = jax.vmap(cinterp, in_axes=(None,None,0))(par, c_DSS, states_tilde) # (N, N_a, N_z)
#     c_nn, _ = jax.vmap(lambda st: eval_nn(par, train, nn, st))(states_tilde)

#     return jnp.mean(((c_nn - c_target)/c_target)**2)
  
#   loss_value, grad = nnx.value_and_grad(loss)(nn)
#   opt_pre.update(grad)

#   return loss_value


# f, ax = plt.subplots(1,3, figsize=(15,5))

# ax[0].plot(model.sol.U)
# ax[1].plot(model.sol.Y_mean)
# ax[2].plot(model.sol.Y_SSS)

# ax[0].set_title('Average, expected, initial value', fontsize=15)
# ax[1].set_title('Average $Y_t^n $', fontsize=15)
# ax[2].set_title('$$', fontsize=15)

# for i in range(3): ax[i].vlines(50, -1, 1, ls='--', color='gray')

# # ax[0].set_ylim([model.sol.U[~jnp.isnan(model.sol.U)].min()-0.001, model.sol.U[~jnp.isnan(model.sol.U)].max()+0.001])
# # ax[1].set_ylim([model.sol.Y_mean[~jnp.isnan(model.sol.Y_mean)].min()-0.001, model.sol.Y_mean[~jnp.isnan(model.sol.Y_mean)].max()+0.001])
# # ax[2].set_ylim([model.sol.max_change[~jnp.isnan(model.sol.max_change)].min()-0.001, model.sol.max_change[~jnp.isnan(model.sol.max_change)].max()+0.001])

# for i in range(3):
#     ax[i].set_xlabel('episode', fontsize=15)

# f.savefig('plots/training.png')

        # cash-on-hand grid, derived from other grids
        # Z = compute_Z( # (1,1,N_Y,N_B,N_B)
        #     par,
        #     par['Y_grid'][None,None,:,None,None],
        #     par['B_grid'][None,None,None,:,None],
        #     par['B_grid'][None,None,None,None,:]
        # )
        # par['m_grid'] = (1+par['r_DSS'])*par['a_grid'][:,None,None,None,None] + Z*par['z_grid'][None,:,None,None,None] # (N_a,N_z,N_Y,N_B,N_B)
        #par['m_grid_diff'] = jnp.diff(par['m_grid'], axis=0)

                # par['m_grid_exo'] = jnp.zeros((par['N_a'], par['N_z']))
        
        # for iz in range(par['N_z']):
        #     m_grid = jnp.array(discretize_assets(
        #         1e-8, par['a_max']*par['m_max_fac'], par['N_a']), dtype=dtype, device=device)
        #     par['m_grid_exo'] = par['m_grid_exo'].at[:, iz].set(m_grid)