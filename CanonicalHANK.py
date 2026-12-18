import jax
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
import optax
from types import SimpleNamespace
import pickle
from scipy.stats import norm
from flax import nnx

from consav.markov import rouwenhorst, log_rouwenhorst, tauchen
from consav.quadrature import normal_gauss_hermite

from _aux import compute_Z, discretize_assets
from srl_repo_funcs import apply_A_T
from nn import setup_nn
from grids import setup_grids
from save_load import save_model, load_model


class CanonicalHANKClass:

    def __init__(self, device, DSS_path, dtype=jnp.float64, par=None, train=None):

        self.device = device
        self.dtype = dtype

        self.load_DSS(DSS_path)

        self.par = self.setup_par()
        self.train = self.setup_train()

        # overwrite with user defined par, train
        for name, user_dict in [('par', par), ('train', train)]:
            if user_dict is not None:
                getattr(self, name).update(user_dict)

        self.sol = self.setup_sol()

        # setup policy
        if self.train['use_nn']:
            setup_nn(self)
        
        else:
            setup_grids(self)


    def setup_par(self):

        device = self.device
        dtype = self.dtype

        par = {}

        # debt process
        par['B_DSS'] = 0.25
        par['B_min'] = 0.05
        par['B_max'] = 0.5
        par['rho_B'] = 0.80
        par['sigma_eps_B_tilde'] = 0.02

        par['omega_B'] = 0.01

        # debt grids
        par['N_B'] = 15 # should be uneven to contain B_DSS
        B_grid, _, _, _, _ = rouwenhorst((1-par['rho_B'])*par['B_DSS'], par['rho_B'], par['sigma_eps_B_tilde'], n=par['N_B'])
        par['B_grid'] = jnp.asarray(B_grid, dtype=dtype, device=device)

        # output / price grid
        par['Y_DSS'] = 1.0
        par['N_Y'] = 15
        par['Y_min'] = 0.6
        par['Y_max'] = 1.25
        par['Y_grid'] = jnp.linspace(par['Y_min'], par['Y_max'], par['N_Y'], dtype=dtype, device=device)

        # other agg.
        par['r_DSS'] = 0.02
        par['G_DSS'] = 0.00

        # households
        par['beta'] = 0.895960

        # transitory income
        par['rho_z'] = 0.91
        par['sigma_z'] = 0.75348*jnp.sqrt(1-par['rho_z']**2) # 0.75348 is std. of log(z)
        par['N_z'] = 7

        z_grid, Pi_z, _, _, _ = log_rouwenhorst(par['rho_z'], par['sigma_z'], n=par['N_z'])
        par['z_grid'] = jnp.asarray(z_grid, dtype=dtype, device=device)
        par['Pi_z'] = jnp.asarray(Pi_z, dtype=dtype, device=device)

        # assets
        par['a_min'] = 0.00
        par['a_max'] = 50.00
        par['N_a'] = 500

        a_grid = discretize_assets(par['a_min'], par['a_max'], par['N_a'])
        par['a_grid'] = jnp.asarray(a_grid, dtype=dtype, device=device)
        
        # total number of idiosyncratic grid points
        par['J'] = par['N_z'] * par['N_a']
        
        # parametrize in (m,z)-space
        par['m_max_fac'] = 1.25
        par['m_grid_exo'] = jnp.repeat(
            jnp.array(discretize_assets(1e-8, par['a_max']*par['m_max_fac'], par['N_a']), dtype=dtype, device=device)[:,None],
            par['N_z'], axis=1
        )
        par['m_grid_diff_exo'] = jnp.diff(par['m_grid_exo'], axis=0)

        # scaling of Y and B inputs
        par['Y_scale'] = 0.5*(par['Y_grid'][-1] - par['Y_grid'][0])
        par['B_scale'] = 0.5*(par['B_grid'][-1] - par['B_grid'][0])

        return par
    
    def setup_train(self):

        par = self.par

        train = {}

        # training
        train['T_update'] = 100
        train['episodes'] = 700
        train['warm_up_episodes'] = 50
        train['N'] = 4*128
        train['N_validate'] = 8*128
        train['sigma_eps_B_tilde_train'] = 0.03
        train['sigma_eps_B_tilde_validate'] = 0.025
        train['key'] = jax.random.key(42)
        train['print_iter'] = 50
        train['do_antithetic'] = True # works very well
        train['do_DSS'] = True # works bad, especially for grids
        train['DeepFOC'] = False

        # pre-training
        train['pre_training_episodes'] = 0 # 1000
        train['print_iter_pre'] = 100
        train['T_pretraining'] = 10
        train['simT_pretraining'] = 100
        train['lr_pre'] = 1e-2
        train['lr_pre_decay'] = 0.01

        # policy
        train['use_nn'] = False
        train['policy_min'] = 1e-4
        train['policy_max'] = 1.00
        train['parametrize_m_z'] = True
        train['price_lags'] = 0

        # grids
        train['lr_grids'] = 0.005
        train['lr_start_decay_grids'] = 50
        train['lr_decay_grids'] = 0.01
        train['grad_clip_grids'] = 1

        # nn
        train['neurons'] = [100,100]
        train['lr_nn'] = 5e-3
        train['lr_start_decay_nn'] = 200
        train['lr_decay_nn'] = 0.01
        train['grad_clip_nn'] = 1
        train['Y_min_nn'] = 0.3
        train['Y_max_nn'] = 1.5
        train['Y_scale_mu'] = 1.0
        train['Y_scale_sigma'] = 0.07794 # expected standard deviation in Y
        train['B_scale_mu'] = par['B_DSS']
        train['B_scale_sigma'] = train['sigma_eps_B_tilde_train']/(jnp.sqrt(1-par['rho_B']))

        # DeepFOC
        train['n_quad'] = 4
        if par['sigma_eps_B_tilde'] == 0.00:
            train['n_quad'] = 1
            train['gh_x'] = jnp.array([0.0], dtype=self.dtype, device=self.device)
            train['gh_w'] = jnp.array([1.0], dtype=self.dtype, device=self.device)
        
        else:
            gh_x, gh_w = normal_gauss_hermite(par['sigma_eps_B_tilde'], train['n_quad'])
            train['gh_x'] = jnp.asarray(gh_x, dtype=self.dtype, device=self.device)
            train['gh_w'] = jnp.asarray(gh_w, dtype=self.dtype, device=self.device)

        # sample step
        train['sample_by_spliting'] = False
        train['sample_update_seperate'] = True
        train['sample_by_carrying'] = False

        if train['sample_update_seperate']:
            train['T_sample'] = 10

        # assert training specs
        assert int(train['sample_update_seperate']) + int(train['sample_by_spliting']) + int(train['sample_by_carrying']) < 2
        if train['do_antithetic']: assert train['N'] % 2 == 0
        if not train['use_nn']: assert train['price_lags'] < 2
        if train['sample_by_carrying']: assert ((par['sigma_eps_B_tilde'] == train['sigma_eps_B_tilde_train']) and (par['sigma_eps_B_tilde'] == train['sigma_eps_B_tilde_validate']))

        return train

    def setup_sol(self):

        device = self.device
        dtype = self.dtype

        train = self.train
        n_entries = train['episodes'] // train['print_iter']

        sol = SimpleNamespace()
        sol.Y_mean = jnp.zeros((n_entries,), device=device, dtype=dtype) + jnp.nan
        sol.Y_low = jnp.zeros((n_entries,), device=device, dtype=dtype) + jnp.nan
        sol.Y_high = jnp.zeros((n_entries,), device=device, dtype=dtype) + jnp.nan
        sol.Y_SSS = jnp.zeros((n_entries,), device=device, dtype=dtype) + jnp.nan
        sol.HtM_SSS = jnp.zeros((n_entries,), device=device, dtype=dtype) + jnp.nan
        sol.U = jnp.zeros((n_entries,), device=device, dtype=dtype) + jnp.nan

        return sol

    def load_DSS(self, path):

        with open(path, 'rb') as f:
            DSS = pickle.load(f)
        DSS['Y'] = 1.0

        self.DSS = DSS

    def load_SSJ(self, folder_path, file_name, print_=False):

        train = self.train

        with open(f'{folder_path}/{file_name}', 'rb') as f:
            SSJ = pickle.load(f)

        sum_of_sq_Y_IRFs = ((SSJ['trans_lin']['B_tilde']['Y']-1)**2).sum()
        scaleB = jnp.sqrt(sum_of_sq_Y_IRFs)

        if print_: print(f'Recommended Y_scale is {scaleB:.3f}*{train['B_scale_sigma']:.5f} = {scaleB*train['B_scale_sigma']:.5f}')

        self.SSJ = SSJ

    def save(self, folder_path, file_name, save_opt=True, save_sol=True):
        return save_model(self, folder_path, file_name, save_opt=save_opt, save_sol=save_sol)

    def load(self, folder_path, file_name, load_opt=True, load_sol=True):
        load_model(self, folder_path, file_name, load_opt=load_opt, load_sol=load_sol)