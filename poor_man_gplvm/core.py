"""Core implementation of the Poor Man's GPLVM."""

import numpy as np
from jax import jit, vmap

import poor_man_gplvm.gp_kernel as gpk
# from .gp_kernel import rbf_kernel,uniform_kernel
import jax.numpy as jnp
import jax
import jax.random as jr
from jax.scipy.special import logsumexp

from abc import ABC, abstractmethod
from poor_man_gplvm import fit_tuning_helper as fth
from poor_man_gplvm import decoder
import tqdm

from poor_man_gplvm.initializer import init_with_pca
import poor_man_gplvm.decoder_latentonly as decoder_latent

# import nemos as nmo
import pynapple as nap

'''
hyperparams = {'tuning_lengthscale':,'movement_variance':,'prior_variance':}
to model non jump can use the transition matrix
at each EM iteration, create the transition matrix based on the hyperparams;
fix lenscale, so eigenvalue and eigenvectors are fixed; but allow a latent mask in decoder such that i can do downsampled test lml for model selection;

For a fixed latent extent, tuning length scales with grid resolution and movement variance with its square.
Currently smoothness penalty for bspline is only supposed for Poisson models

ma_neuron can either be n_neuron, or n_time x n_neuron, which is useful for subselecting samples

(currently removed bspline to make the package not dependent on nemos)
'''

# TODO:


def generate_basis(lengthscale,n_latent_bin,explained_variance_threshold_basis = 0.999,include_bias=True,basis_type='rbf',custom_kernel=None, *, legacy_fourth_root=False):
    '''
    if custom_kernel is provided, then use it to generate the basis; lengthscale, n_latent_bin are no longer used
    '''
    # use rbf kernel eigenspectrum to determine n basis
    if custom_kernel is not None:
        basis_type = 'custom_kernel'
    
    if basis_type == 'rbf':
        possible_latent_bin = jnp.arange(n_latent_bin)
        tuning_kernel,log_tuning_kernel = vmap(vmap(lambda x,y: gpk.rbf_kernel(x,y,lengthscale,1.),in_axes=(0,None),out_axes=0),out_axes=1,in_axes=(None,0))(possible_latent_bin,possible_latent_bin)
    elif basis_type == 'custom_kernel':
        assert custom_kernel is not None, "custom_kernel must be provided when basis_type is custom_kernel"
        tuning_kernel = custom_kernel
    else:
        raise ValueError(f"Unknown basis type: {basis_type}")

    tuning_basis, sing_val, _ = jnp.linalg.svd(tuning_kernel)
    n_basis = (jnp.cumsum(sing_val / sing_val.sum()) < explained_variance_threshold_basis).sum() + 1
    scale = jnp.sqrt(sing_val[:n_basis])
    if legacy_fourth_root:
        scale = jnp.sqrt(scale)
    tuning_basis = tuning_basis[:, :n_basis] * scale[None, :]
    if include_bias:
        tuning_basis = jnp.concatenate([jnp.ones((n_latent_bin,1)),tuning_basis],axis=1)
    return tuning_basis


class _MovementVarianceState:
    """Restore the variance units used by the continuous transition kernel."""

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "movement_variance_units" not in state:
            for name in ("movement_variance", "movement_variance_per_dim"):
                if name in state:
                    width = np.asarray(state[name], dtype=float)
                    setattr(self, name, np.square(width) / 2.0)
            self.movement_variance_units = "bins_squared"
        elif state["movement_variance_units"] != "bins_squared":
            raise ValueError(f"Unknown movement variance units: {state['movement_variance_units']!r}")


class AbstractGPLVM1D(_MovementVarianceState, ABC):
    """GPLVM with smooth 1d latent (no dynamics).
    The latent governs firing rate with smooth temporal transitions.
    """
    
    def __init__(self, n_neuron, n_latent_bin=100, tuning_lengthscale=5., param_prior_std=1.,
                 movement_variance=0.5, explained_variance_threshold_basis=0.999,
                 rng_init_int=123, w_init_variance=1., w_init_mean=0.,basis_type='rbf',custom_tuning_kernel=None,custom_transition_kernel=None,smoothness_penalty=0.):
        self.n_latent_bin = n_latent_bin
        self.tuning_lengthscale = tuning_lengthscale
        self.param_prior_std = param_prior_std
        self.movement_variance_units = "bins_squared"
        self.movement_variance = movement_variance
        self.explained_variance_threshold_basis = explained_variance_threshold_basis
        self.rng_init_int = rng_init_int
        self.rng_init = jr.PRNGKey(rng_init_int)
        self.n_neuron = n_neuron
        self.possible_latent_bin = jnp.arange(self.n_latent_bin)
        self.w_init_variance = w_init_variance
        self.w_init_mean = w_init_mean
        self.smoothness_penalty = smoothness_penalty
        # generate the basis
        self.legacy_fourth_root = False
        self.basis_type = basis_type
        self.custom_tuning_kernel = custom_tuning_kernel
        self.tuning_basis = generate_basis(self.tuning_lengthscale, self.n_latent_bin, 
                                         self.explained_variance_threshold_basis, include_bias=True,basis_type=basis_type,custom_kernel=custom_tuning_kernel)
        self.n_basis = self.tuning_basis.shape[1]
        
        self.custom_transition_kernel = custom_transition_kernel
        # default masks
        self.ma_neuron_default = jnp.ones(self.n_neuron)
        self.ma_latent_default = jnp.ones(self.n_latent_bin)

        # initialize the params and tuning
        self.initialize_params(self.rng_init)

    @property
    def custom_transition_kernel(self):
        """
        Custom latent transition kernel for the *continuous* dynamics.

        Note: assigning to this attribute also refreshes cached log-transition matrices
        (e.g. `log_latent_transition_kernel` / `log_latent_transition_kernel_l`) so any
        post-fit decoder that consumes the cached logs will be consistent.

        Backward-compat: old pickles may have a raw `custom_transition_kernel` entry in
        `__dict__` (pre-property). We read it if `_custom_transition_kernel` is absent.
        """
        d = object.__getattribute__(self, "__dict__")
        if "_custom_transition_kernel" in d:
            return d["_custom_transition_kernel"]
        if "custom_transition_kernel" in d:
            return d["custom_transition_kernel"]
        return None

    @custom_transition_kernel.setter
    def custom_transition_kernel(self, custom_transition_kernel):
        d = object.__getattribute__(self, "__dict__")
        # remove legacy storage key if present (old pickles)
        if "custom_transition_kernel" in d:
            d.pop("custom_transition_kernel", None)
        d["_custom_transition_kernel"] = custom_transition_kernel
        self._refresh_transition_cache()

    def _refresh_transition_cache(self):
        """
        Refresh cached transition kernels derived from `custom_transition_kernel`.
        Latent-only models cache `log_latent_transition_kernel` (and `latent_transition_kernel`).
        """
        latent_transition_kernel, log_latent_transition_kernel = gpk.create_transition_prob_latent_1d(
            self.possible_latent_bin,
            self.movement_variance,
            custom_kernel=self.custom_transition_kernel,
        )
        self.latent_transition_kernel = latent_transition_kernel
        self.log_latent_transition_kernel = log_latent_transition_kernel
        return self

    def _post_unpickle_fixup_transition_cache(self):
        """
        Best-effort compatibility for old pickles:
        - migrate legacy `custom_transition_kernel` -> `_custom_transition_kernel`
        - (re)create cached log kernels if missing
        """
        d = object.__getattribute__(self, "__dict__")
        if "_custom_transition_kernel" not in d:
            if "custom_transition_kernel" in d:
                d["_custom_transition_kernel"] = d.pop("custom_transition_kernel")
            else:
                d["_custom_transition_kernel"] = None
        if "possible_latent_bin" not in d and "n_latent_bin" in d:
            self.possible_latent_bin = jnp.arange(self.n_latent_bin)
        if "log_latent_transition_kernel" not in d:
            self._refresh_transition_cache()
        return self
    
    @abstractmethod
    def get_tuning(self, params, hyperparam, tuning_basis):
        '''
        hyperparam currently not used; for potential alternative parameterizations
        '''
        pass
    
    def initialize_params(self, key):
        params_init_w = jax.random.normal(key, (self.n_basis, self.n_neuron)) * jnp.sqrt(self.w_init_variance)
        params_init = params_init_w
        tuning_init = self.get_tuning(params_init, hyperparam={}, tuning_basis=self.tuning_basis)
        self.params = params_init
        self.tuning = tuning_init
        return params_init, tuning_init

    @abstractmethod
    def _decode_latent(self, y, tuning, hyperparam, log_latent_transition_kernel, ma_neuron, 
                      ma_latent=None, likelihood_scale=1., n_time_per_chunk=10000):
        '''
        decode the latent (no dynamics)
        y: observed data, spike counts here; n_time x n_neuron
        log_latent_transition_kernel: n_latent x n_latent
        '''
        pass

    def decode_latent(self, y, tuning=None, hyperparam={}, ma_neuron=None, ma_latent=None, 
                     likelihood_scale=1., n_time_per_chunk=10000, t_l=None,
                     custom_transition_kernel=None):
        '''
        y: n_time x n_neuron, can be np array or TsdFrame. Its .t overrides t_l if TsdFrame
        if t_l is provided, then return TsdFrame
        '''
        if isinstance(y,nap.TsdFrame):
            t_l = y.t
            y = y.d
        if tuning is None:
            tuning = self.tuning
        if ma_neuron is None:
            ma_neuron = self.ma_neuron_default
        if ma_latent is None:
            ma_latent = self.ma_latent_default
        
        movement_variance = hyperparam.get('movement_variance', self.movement_variance)
        if hasattr(self,'custom_transition_kernel') and custom_transition_kernel is None: # check for attribute for backward compatibility
            custom_transition_kernel_ = self.custom_transition_kernel
        else:
            custom_transition_kernel_ = custom_transition_kernel

        latent_transition_kernel, log_latent_transition_kernel = gpk.create_transition_prob_latent_1d(
            self.possible_latent_bin, movement_variance, custom_kernel=custom_transition_kernel_)
        
        log_posterior_all, log_marginal_final, log_causal_posterior_all, log_one_step_predictive_marginals_all, log_accumulated_joint_total, log_likelihood_all = self._decode_latent(
            y, tuning, hyperparam, log_latent_transition_kernel, ma_neuron, 
            ma_latent=ma_latent, likelihood_scale=likelihood_scale, n_time_per_chunk=n_time_per_chunk)
        
        posterior_all = np.exp(log_posterior_all)
        if t_l is not None:
            posterior_all = nap.TsdFrame(d=posterior_all,t=t_l)
        
        decoding_res = {
            'log_posterior_all': np.array(log_posterior_all),
            'log_marginal_final': log_marginal_final.item(),
            'posterior_all': posterior_all,
            'log_one_step_predictive_marginals_all': log_one_step_predictive_marginals_all,
            'log_likelihood_all': np.array(log_likelihood_all)
        }
        
        # Compute transition probabilities from accumulated joint
        if log_accumulated_joint_total is not None:
            transition_posterior_prob_res = decoder_latent.compute_transition_posterior_prob_latent(log_accumulated_joint_total)
            decoding_res.update(transition_posterior_prob_res)

        return decoding_res

    def decode_latent_naive_bayes(self, y, tuning=None, hyperparam={}, ma_neuron=None, ma_latent=None, 
                                 likelihood_scale=1., n_time_per_chunk=10000, dt_l=1., observation_model=None,t_l=None):
        '''
        decode the latent using naive bayes, not temporal smoothing
        '''
        if isinstance(y,nap.TsdFrame):
            t_l = y.t
            y = y.d
        if ma_neuron is None:
            ma_neuron = self.ma_neuron_default
        if ma_latent is None:
            ma_latent = self.ma_latent_default
        if tuning is None:
            tuning = self.tuning
        
        log_posterior_latent, log_marginal_l, log_marginal_total, ll_per_pos_l = decoder.get_naive_bayes_ma_chunk(
            y, tuning, hyperparam, ma_neuron, ma_latent, dt_l=dt_l, 
            n_time_per_chunk=n_time_per_chunk, observation_model=observation_model)
        posterior_latent = np.exp(log_posterior_latent)
        if t_l is not None:
            posterior_latent = nap.TsdFrame(d=posterior_latent,t=t_l)
        decoding_res = {
            'log_posterior_latent': np.array(log_posterior_latent),
            'log_marginal_l': np.array(log_marginal_l),
            'log_marginal_total': log_marginal_total.item(),
            'posterior_latent': posterior_latent,
            'll_per_pos_l': np.array(ll_per_pos_l),
        }
        return decoding_res

    def sample_latent(self, T, key=jax.random.PRNGKey(0), movement_variance=0.5, init_latent=None):
        if hasattr(self,'custom_transition_kernel'): # check for attribute for backward compatibility
            custom_transition_kernel_ = self.custom_transition_kernel
        else:
            custom_transition_kernel_ = None
        latent_transition_kernel, log_latent_transition_kernel = gpk.create_transition_prob_latent_1d(
            self.possible_latent_bin, movement_variance, custom_kernel=custom_transition_kernel_)

        if init_latent is None:
            init_latent = jax.random.choice(key, self.possible_latent_bin)
        
        key_l = jax.random.split(key, T)
        latent_prev = init_latent
        carry_init = latent_prev

        @jit
        def step(carry, key):
            latent_prev = carry 
            latent_curr = jax.random.choice(key, self.possible_latent_bin, 
                                          p=latent_transition_kernel[latent_prev])
            carry = latent_curr
            return carry, latent_curr

        _, latent_l = jax.lax.scan(step, carry_init, xs=key_l)
        return latent_l

    def sample(self, T, hyperparam={}, key=jax.random.PRNGKey(0), init_latent=None, dt=1., tuning=None):
        '''
        sample both latent and y
        '''
        key_l = jax.random.split(key, T)
        movement_variance = hyperparam.get('movement_variance', self.movement_variance)
        latent_l = self.sample_latent(T, key_l[0], movement_variance, init_latent)
        y_l = self.sample_y(latent_l, hyperparam, tuning, dt, key_l[1])
        return latent_l, y_l
    
    def init_latent_posterior(self, T, key, random_scale=0.1):
        '''
        initialize the posterior of the latent (no dynamics dimension)
        '''
        posterior = jnp.ones((T, self.n_latent_bin)) / self.n_latent_bin
        posterior = posterior + jax.random.uniform(key, shape=posterior.shape) * random_scale
        posterior = posterior / posterior.sum(axis=1, keepdims=True)
        log_posterior = jnp.log(posterior)
        log_posterior = jnp.where(log_posterior == -jnp.inf, -1e40, log_posterior)
        return log_posterior, posterior
    
    @abstractmethod
    def m_step(self, param_curr, y, log_posterior_curr, tuning_basis, hyperparam, opt_state_curr=None):
        '''
        m-step
        '''
        pass
    
    def fit_em(self, y, hyperparam={}, key=jax.random.PRNGKey(0), n_iter=20,
               log_posterior_init=None, opt_state_curr=None, ma_neuron=None, ma_latent=None, 
               n_time_per_chunk=10000, dt=1., likelihood_scale=1., save_every=None, 
               posterior_init_kwargs={'random_scale': 0.1}, verboase=True, **kwargs):
        '''
        fit the model using EM
        '''
        if isinstance(y,nap.TsdFrame):
            y_ =jnp.array(y.d)
        else:
            y_ =jnp.array(y)
        
        # use existing or update ingredients for fitting
        tuning_lengthscale = hyperparam.get('tuning_lengthscale', self.tuning_lengthscale)
        movement_variance = hyperparam.get('movement_variance', self.movement_variance)

        self.tuning_lengthscale = tuning_lengthscale
        self.movement_variance = movement_variance

        if save_every is None:
            save_every = n_iter

        log_posterior_all_saved = []
        params_saved = []
        tuning_saved = []
        iter_saved = []
        log_marginal_saved = []

        if hasattr(self,'custom_transition_kernel'): # check for attribute for backward compatibility
            custom_transition_kernel_ = self.custom_transition_kernel
        else:
            custom_transition_kernel_ = None
        _, log_latent_transition_kernel = gpk.create_transition_prob_latent_1d(
            self.possible_latent_bin, movement_variance, custom_kernel=custom_transition_kernel_)
        
        if ma_neuron is None:
            ma_neuron = self.ma_neuron_default
        if ma_latent is None:
            ma_latent = self.ma_latent_default

        # generate the basis if new tuning_lengthscale is provided
        if 'tuning_lengthscale' in hyperparam:
            custom_tuning_kernel_ = self.custom_tuning_kernel if hasattr(self, 'custom_tuning_kernel') else None
            tuning_basis = generate_basis(tuning_lengthscale, self.n_latent_bin, 
                                        self.explained_variance_threshold_basis, include_bias=True, basis_type=self.basis_type, custom_kernel=custom_tuning_kernel_,
                                        legacy_fourth_root=getattr(self, 'legacy_fourth_root', True))
        else:
            tuning_basis = self.tuning_basis
        
        if log_posterior_init is None:
            log_posterior_init, posterior_init = self.init_latent_posterior(y_.shape[0], key, 
                                                                          **posterior_init_kwargs)
            key, _ = jax.random.split(key, 2)
        
        log_posterior_curr = log_posterior_init
        log_marginal_l = []
        m_step_res_l = {}
        params = self.params
        
        
        for i in tqdm.trange(n_iter,desc='EM',disable=not verboase):
            # M-step with optimizer state continuity
            
            m_res = self.m_step(params, y_, log_posterior_curr, tuning_basis, hyperparam, 
                              opt_state_curr=opt_state_curr)
            if i == 0:
                m_step_res_l = {k: [] for k in m_res.keys()}
            for k in m_res.keys():
                if k not in ['params', 'opt_state']:  # Don't save params in history
                    m_step_res_l[k].append(m_res[k])
            
            params = m_res['params']
            # Update optimizer state for next iteration (if available)
            opt_state_curr = m_res.get('opt_state', None)
            
            tuning = self.get_tuning(params, hyperparam, tuning_basis)
            # E-step
            log_posterior_all, log_marginal_final, log_causal_posterior_all, log_one_step_predictive_marginals_allchunk, log_accumulated_joint_total, log_likelihood_all = self._decode_latent(
                y_, tuning, hyperparam, log_latent_transition_kernel, ma_neuron, ma_latent, 
                likelihood_scale=likelihood_scale, n_time_per_chunk=n_time_per_chunk)

            log_posterior_curr = log_posterior_all  # no need to sum over dynamics dimension
            log_marginal_l.append(log_marginal_final)

            if i % save_every == 0:
                log_posterior_all_saved.append(log_posterior_all)
                params_saved.append(params)
                tuning_saved.append(tuning)
                log_marginal_saved.append(log_marginal_final)
                iter_saved.append(i)
        
        # update attributes
        self.params = params
        self.tuning = tuning
        self.log_marginal_final = log_marginal_final
        self.log_latent_transition_kernel = log_latent_transition_kernel
        self.tuning_basis = tuning_basis

        posterior = np.exp(log_posterior_all)  # n_time x n_latent
        
        if isinstance(y,nap.TsdFrame):
            
            posterior = nap.TsdFrame(d=posterior,t=y.t)
        
        em_res = {
            'log_posterior_all_saved': log_posterior_all_saved,
            'log_posterior_init': log_posterior_init,
            'params_saved': params_saved,
            'tuning_saved': tuning_saved,
            'iter_saved': iter_saved,
            'params': params,
            'tuning': tuning,
            'log_posterior_final': log_posterior_all,
            'log_marginal': log_marginal_final,
            'log_marginal_l': log_marginal_l,
            'log_marginal_saved': log_marginal_saved,
            'posterior': posterior,
            'm_step_res_l': m_step_res_l,
            
        }
        return em_res

    def set_custom_transition_kernel(self, custom_transition_kernel):
        """
        Convenience setter so a pickled/restored model can swap transition behavior without re-init.
        For latent-only models, this is a n_latent x n_latent transition matrix (row-normalized inside decoder).

        Side-effect: updates cached `log_latent_transition_kernel`.
        """
        self.custom_transition_kernel = custom_transition_kernel
        return self


class AbstractGPLVMJump1D(_MovementVarianceState, ABC):
    """GPLVM with smooth 1d latent + jumps.
    The latent governs firing rate; the dynamics governs the transition probabilities between the latent states;
    """
    
    def __init__(self,n_neuron, n_latent_bin = 100, tuning_lengthscale=1.,param_prior_std=1.,
                 movement_variance=0.5,
                 explained_variance_threshold_basis=0.999,
                 rng_init_int = 123,
                 w_init_variance=1.,
                 w_init_mean=0.,
                 p_move_to_jump=0.01,
                 p_jump_to_move=0.01,
                 basis_type='rbf',
                 custom_tuning_kernel=None,
                 custom_transition_kernel=None, # for latent transition in the continuous dynamics
                 smoothness_penalty=0.
                 ):
        self.n_latent_bin = n_latent_bin
        self.tuning_lengthscale = tuning_lengthscale
        self.param_prior_std = param_prior_std
        self.movement_variance_units = "bins_squared"
        self.movement_variance = movement_variance
        self.p_move_to_jump = p_move_to_jump
        self.p_jump_to_move = p_jump_to_move
        self.explained_variance_threshold_basis = explained_variance_threshold_basis
        self.rng_init_int = rng_init_int
        self.rng_init = jr.PRNGKey(rng_init_int)
        self.n_neuron = n_neuron
        self.possible_latent_bin = jnp.arange(self.n_latent_bin)
        self.possible_dynamics = jnp.arange(2)
        self.w_init_variance = w_init_variance
        self.w_init_mean = w_init_mean
        self.custom_transition_kernel = custom_transition_kernel

        # generate the basis
        self.legacy_fourth_root = False
        self.basis_type = basis_type
        self.custom_tuning_kernel = custom_tuning_kernel
        self.tuning_basis = generate_basis(
            self.tuning_lengthscale, self.n_latent_bin, self.explained_variance_threshold_basis,
            include_bias=True, basis_type=basis_type, custom_kernel=self.custom_tuning_kernel
        )
        self.n_basis = self.tuning_basis.shape[1]
        self.smoothness_penalty = smoothness_penalty
        # default masks
        self.ma_neuron_default = jnp.ones(self.n_neuron)
        self.ma_latent_default = jnp.ones(self.n_latent_bin)

        # initialize the params and tuning
        self.initialize_params(self.rng_init)

    @property
    def custom_transition_kernel(self):
        """
        Custom latent transition kernel for the *continuous/move* dynamics (jump stays uniform).

        Note: assigning to this attribute also refreshes cached log-transition matrices
        (`log_latent_transition_kernel_l`, `log_dynamics_transition_kernel`) so any post-fit
        decoder that consumes the cached logs will be consistent.

        Backward-compat: old pickles may have a raw `custom_transition_kernel` entry in
        `__dict__` (pre-property). We read it if `_custom_transition_kernel` is absent.
        """
        d = object.__getattribute__(self, "__dict__")
        if "_custom_transition_kernel" in d:
            return d["_custom_transition_kernel"]
        if "custom_transition_kernel" in d:
            return d["custom_transition_kernel"]
        return None

    @custom_transition_kernel.setter
    def custom_transition_kernel(self, custom_transition_kernel):
        d = object.__getattribute__(self, "__dict__")
        if "custom_transition_kernel" in d:
            d.pop("custom_transition_kernel", None)
        d["_custom_transition_kernel"] = custom_transition_kernel
        self._refresh_transition_cache()

    def _refresh_transition_cache(self):
        """
        Refresh cached transition kernels derived from `custom_transition_kernel`.
        Jump models cache `log_latent_transition_kernel_l` and `log_dynamics_transition_kernel`.
        """
        (
            latent_transition_kernel_l,
            log_latent_transition_kernel_l,
            dynamics_transition_kernel,
            log_dynamics_transition_kernel,
        ) = gpk.create_transition_prob_1d(
            self.possible_latent_bin,
            self.possible_dynamics,
            self.movement_variance,
            self.p_move_to_jump,
            self.p_jump_to_move,
            custom_kernel=self.custom_transition_kernel,
        )
        self.latent_transition_kernel_l = latent_transition_kernel_l
        self.log_latent_transition_kernel_l = log_latent_transition_kernel_l
        self.dynamics_transition_kernel = dynamics_transition_kernel
        self.log_dynamics_transition_kernel = log_dynamics_transition_kernel
        return self

    def _post_unpickle_fixup_transition_cache(self):
        """
        Best-effort compatibility for old pickles:
        - migrate legacy `custom_transition_kernel` -> `_custom_transition_kernel`
        - (re)create cached log kernels if missing
        """
        d = object.__getattribute__(self, "__dict__")
        if "_custom_transition_kernel" not in d:
            if "custom_transition_kernel" in d:
                d["_custom_transition_kernel"] = d.pop("custom_transition_kernel")
            else:
                d["_custom_transition_kernel"] = None
        if "possible_latent_bin" not in d and "n_latent_bin" in d:
            self.possible_latent_bin = jnp.arange(self.n_latent_bin)
        if "possible_dynamics" not in d:
            self.possible_dynamics = jnp.arange(2)
        if ("log_latent_transition_kernel_l" not in d) or ("log_dynamics_transition_kernel" not in d):
            self._refresh_transition_cache()
        return self
    
    @abstractmethod
    def get_tuning(self,params,hyperparam,tuning_basis):
        '''
        hyperparam currently not used; for potential alternative parameterizations
        '''
        pass
    
    def initialize_params(self,key):
        params_init_w = jax.random.normal(key,(self.n_basis,self.n_neuron)) * jnp.sqrt(self.w_init_variance) + self.w_init_mean # prior_hyper here is variance
        # params_init_b = jax.random.normal(key,(self.n_neuron,)) * jnp.sqrt(self.b_init_variance) + self.b_init_mean
        # params_init = (params_init_w,params_init_b)
        params_init = params_init_w
        tuning_init = self.get_tuning(params_init,hyperparam={},tuning_basis=self.tuning_basis)
        self.params = params_init
        self.tuning = tuning_init
        return params_init,tuning_init

    # this is called by the fit_em function; the transition matrices are given so that they are not recomputed every time
    @abstractmethod
    def _decode_latent(self,y,tuning,hyperparam,log_latent_transition_kernel_l,log_dynamics_transition_kernel,ma_neuron,ma_latent=None,likelihood_scale=1.,n_time_per_chunk=10000):
        '''
        decode the latent and dynamics
        y: observed data, spike counts here; n_time x n_neuron

        log_latent_transition_kernel_l: n_dynamics x n_latent x n_latent
        log_dynamics_transition_kernel: n_dynamics x n_dynamics
        '''
        pass

    
    
    # this is a more convenient call after fitting; hyperparam is used when available, if not then use the self.xxx
    def decode_latent(self,y,tuning=None,hyperparam={},ma_neuron=None,ma_latent=None,
                      likelihood_scale=1.,n_time_per_chunk=10000,t_l=None,
                      custom_transition_kernel=None):
        '''
        y: n_time x n_neuron, can be np array or TsdFrame. Its .t overrides t_l if TsdFrame
        if t_l is provided, then return TsdFrame

        custom_transition_kernel:
        - Single (K,K) matrix or None: only the continuous (index 0) latent transition is replaced;
          jump (index 1) stays uniform. Standard 2-dynamics model.
        - List of (K,K) matrices: multi-dynamics mode. One latent kernel per list element + one uniform
          fragmented dynamics. Dynamics: use hyperparam['p_dynamics_transmat'] if provided (full (K+1,K+1)
          matrix); else p_stay (hyperparam['p_stay'] or max(1-p_jump_to_move, 1-p_move_to_jump)).
          Only as argument to decode_latent; do not set self.custom_transition_kernel = list.
        - When using multi-dynamics, do not: rely on index 0 = continuous or -1 = fragmented;
          use clean_jump.compute_clean_transition_and_decode; use select_inverse_temperature_match_step_continuous;
          or use helpers that assume posterior_dynamics_marg has exactly 2 columns or column 0 = P(continuous).
        '''
        if isinstance(y,nap.TsdFrame):
            t_l = y.t
            y = y.d
        if tuning is None:
            tuning = self.tuning
        if ma_neuron is None:
            ma_neuron = self.ma_neuron_default
        if ma_latent is None:
            ma_latent = self.ma_latent_default
        
        movement_variance = hyperparam.get('movement_variance',self.movement_variance)
        p_move_to_jump = hyperparam.get('p_move_to_jump',self.p_move_to_jump)
        p_jump_to_move = hyperparam.get('p_jump_to_move',self.p_jump_to_move)
        if hasattr(self,'custom_transition_kernel') and custom_transition_kernel is None: # check for attribute for backward compatibility
            custom_transition_kernel_ = self.custom_transition_kernel
        else:
            custom_transition_kernel_ = custom_transition_kernel
        if isinstance(custom_transition_kernel_, (list, tuple)):
            p_dynamics_transmat = hyperparam.get('p_dynamics_transmat', None)
            if p_dynamics_transmat is not None:
                latent_transition_kernel_l, log_latent_transition_kernel_l, dynamics_transition_kernel, log_dynamics_transition_kernel = gpk.create_transition_prob_from_transmat_list(
                    self.possible_latent_bin, custom_transition_kernel_, p_dynamics_transmat=p_dynamics_transmat)
            else:
                p_stay = hyperparam.get('p_stay', None)
                if p_stay is None:
                    p_stay = max(1.0 - self.p_jump_to_move, 1.0 - self.p_move_to_jump)
                latent_transition_kernel_l, log_latent_transition_kernel_l, dynamics_transition_kernel, log_dynamics_transition_kernel = gpk.create_transition_prob_from_transmat_list(
                    self.possible_latent_bin, custom_transition_kernel_, p_stay=p_stay)
        else:
            latent_transition_kernel_l, log_latent_transition_kernel_l, dynamics_transition_kernel, log_dynamics_transition_kernel = gpk.create_transition_prob_1d(
                self.possible_latent_bin, self.possible_dynamics, movement_variance, p_move_to_jump, p_jump_to_move, custom_kernel=custom_transition_kernel_)
        log_posterior_all,log_marginal_final,log_causal_posterior_all,log_one_step_predictive_marginals_all,log_accumulated_joint_total,log_likelihood_all= self._decode_latent(y,tuning,hyperparam,log_latent_transition_kernel_l,log_dynamics_transition_kernel,ma_neuron,ma_latent=ma_latent,likelihood_scale=likelihood_scale,n_time_per_chunk=n_time_per_chunk)
        
        posterior_all = np.exp(log_posterior_all)
        posterior_latent_marg = posterior_all.sum(axis=1)
        posterior_dynamics_marg = posterior_all.sum(axis=2)
        if t_l is not None:
            posterior_latent_marg = nap.TsdFrame(d=posterior_latent_marg,t=t_l)
            posterior_dynamics_marg = nap.TsdFrame(d=posterior_dynamics_marg,t=t_l)
        
     
        
        decoding_res = {'log_posterior_all':np.array(log_posterior_all),
                        'log_marginal_final':log_marginal_final.item(),
                        'posterior_all':posterior_all,
                        'posterior_latent_marg':posterior_latent_marg,
                        'posterior_dynamics_marg':posterior_dynamics_marg,
                        'log_one_step_predictive_marginals_all':log_one_step_predictive_marginals_all,
                        'log_likelihood_all':np.array(log_likelihood_all)}
                # Compute transition probabilities from accumulated joint
        # log_accumulated_joint_total: (n_dynamics_curr, n_dynamics_next, n_latent_curr, n_latent_next)
        if log_accumulated_joint_total is not None:
            transition_posterior_prob_res = decoder.compute_transition_posterior_prob(log_accumulated_joint_total)
            decoding_res.update(transition_posterior_prob_res)

        return decoding_res

    def decode_latent_naive_bayes(self,y,tuning=None,hyperparam={},ma_neuron=None,ma_latent=None,likelihood_scale=1.,n_time_per_chunk=10000,dt_l=1.,observation_model=None,t_l=None):
        '''
        y: n_time x n_neuron, can be np array or TsdFrame. Its .t overrides t_l if TsdFrame
        decode the latent using naive bayes, not temporal smoothing; wrapper of decoder.get_naive_bayes_ma_chunk, conveniently making many arguments optional
        '''
        if isinstance(y,nap.TsdFrame):
            t_l = y.t
            y = y.d
        if ma_neuron is None:
            ma_neuron = self.ma_neuron_default
        if ma_latent is None:
            ma_latent = self.ma_latent_default
        if tuning is None:
            tuning = self.tuning
        
        log_posterior_latent,log_marginal_l,log_marginal_total,ll_per_pos_l = decoder.get_naive_bayes_ma_chunk(y,tuning,hyperparam,ma_neuron,ma_latent,dt_l=dt_l,n_time_per_chunk=n_time_per_chunk,observation_model=observation_model)
        posterior_latent = np.exp(log_posterior_latent)
        if t_l is not None:
            posterior_latent = nap.TsdFrame(d=posterior_latent,t=t_l)
        decoding_res = {'log_posterior_latent':np.array(log_posterior_latent),
                        'log_marginal_l':np.array(log_marginal_l),
                        'log_marginal_total':log_marginal_total.item(),
                        'posterior_latent':posterior_latent,
                        'll_per_pos_l':np.array(ll_per_pos_l),
                        }
        return decoding_res

    def sample_latent(self,T,key=jax.random.PRNGKey(0),movement_variance=0.5,p_move_to_jump=0.01,p_jump_to_move=0.01,
                      init_dynamics=None,init_latent=None):
        
        latent_transition_kernel_l,log_latent_transition_kernel_l,dynamics_transition_kernel,log_dynamics_transition_kernel = gpk.create_transition_prob_1d(self.possible_latent_bin,self.possible_dynamics,movement_variance,p_move_to_jump,p_jump_to_move)

        if init_dynamics is None:
            init_dynamics = jax.random.choice(key,self.possible_dynamics)
        if init_latent is None:
            init_latent = jax.random.choice(key,self.possible_latent_bin)
        key_l = jax.random.split(key,T)
        dynamics_prev = init_dynamics
        latent_prev = init_latent

        # nontuning_state_l = [nontuning_state_prev]
        # tuning_state_l = [tuning_state_prev]
        carry_init = (dynamics_prev, latent_prev)

        @jit
        def step(carry, key):
            k1,k2=jax.random.split(key,2)
            dynamics_prev,latent_prev = carry 
            dynamics_curr = jax.random.choice(k1,self.possible_dynamics, p=dynamics_transition_kernel[dynamics_prev])
            latent_curr = jax.random.choice(k2, self.possible_latent_bin,p=latent_transition_kernel_l[dynamics_curr][latent_prev])
            carry = dynamics_curr,latent_curr
            state = jnp.array([dynamics_curr,latent_curr])
            return carry, state

        _,latent_l=jax.lax.scan(step,carry_init,xs=key_l)

        return latent_l

    
    def sample(self,T,hyperparam={},key=jax.random.PRNGKey(0),
                      init_dynamics=None,init_latent=None,dt=1.,tuning=None):
        '''
        sample both latent and y
        '''
        key_l = jax.random.split(key,T)
        movement_variance = hyperparam.get('movement_variance',self.movement_variance)
        p_move_to_jump = hyperparam.get('p_move_to_jump',self.p_move_to_jump)
        p_jump_to_move = hyperparam.get('p_jump_to_move',self.p_jump_to_move)
        latent_l = self.sample_latent(T,key_l[0],movement_variance,p_move_to_jump,p_jump_to_move,init_dynamics,init_latent)
        y_l = self.sample_y(latent_l[:,1],hyperparam,tuning,dt,key_l[1]) # only using the latent and not the dynamics
        return latent_l,y_l
    
    def init_latent_posterior(self,T,key,random_scale=0.1):
        '''
        initialize the posterior of the latent
        start with equal posterior but add some noise then renormalize
        '''
        # posterior = jnp.ones((T,self.n_latent_bin)) / self.n_latent_bin
        # posterior = posterior + jax.random.uniform(key,shape=posterior.shape) * random_scale
        
        posterior = jax.random.uniform(key,shape=(T,self.n_latent_bin)) * random_scale # try just random init
        posterior = posterior / posterior.sum(axis=1,keepdims=True)
        log_posterior = jnp.log(posterior)
        log_posterior = jnp.where(log_posterior ==-jnp.inf,-1e40,log_posterior)
        return log_posterior,posterior
    
    @abstractmethod
    def m_step(self, param_curr, y, log_posterior_curr, tuning_basis, hyperparam, opt_state_curr=None):
        '''
        m-step
        '''
        pass
    
    def fit_em(self,y,hyperparam={},key=jax.random.PRNGKey(0),
                    n_iter=20,
                      log_posterior_init=None,opt_state_curr=None,ma_neuron=None,ma_latent=None,n_time_per_chunk=10000,dt=1.,likelihood_scale=1.,
                      save_every=None,posterior_init_kwargs={'random_scale':0.1},verboase=True,
                      custom_transition_kernel=None,
                      **kwargs):
        '''
        fit the model using 
        after fitting EM with new hyperparam, also update the class attributes, so that post hoc analysis is simpler
        '''
        
        if isinstance(y,nap.TsdFrame):
            y_ =jnp.array(y.d)
        else:
            y_ =jnp.array(y)

        # use existing or update ingredients for fitting
        tuning_lengthscale = hyperparam.get('tuning_lengthscale',self.tuning_lengthscale)
        movement_variance = hyperparam.get('movement_variance',self.movement_variance)
        p_move_to_jump = hyperparam.get('p_move_to_jump',self.p_move_to_jump)
        p_jump_to_move = hyperparam.get('p_jump_to_move',self.p_jump_to_move)

        self.tuning_lengthscale = tuning_lengthscale
        self.movement_variance = movement_variance
        self.p_move_to_jump = p_move_to_jump
        self.p_jump_to_move = p_jump_to_move

        if save_every is None:
            save_every = n_iter

        log_posterior_all_saved = []
        params_saved = []
        tuning_saved = []
        iter_saved = []
        log_marginal_saved = []

        custom_transition_kernel_attr = self.custom_transition_kernel if hasattr(self, 'custom_transition_kernel') else None
        custom_transition_kernel_ = custom_transition_kernel_attr if custom_transition_kernel is None else custom_transition_kernel
        if custom_transition_kernel is not None:
            self.custom_transition_kernel = custom_transition_kernel
        _, log_latent_transition_kernel_l, _, log_dynamics_transition_kernel = gpk.create_transition_prob_1d(
            self.possible_latent_bin, self.possible_dynamics, movement_variance, p_move_to_jump, p_jump_to_move,
            custom_kernel=custom_transition_kernel_
        )
        
        if ma_neuron is None:
            ma_neuron = self.ma_neuron_default
        if ma_latent is None:
            ma_latent = self.ma_latent_default

        # generate the basis if new tuning_lengthscale is provided
        if 'tuning_lengthscale' in hyperparam:
            custom_tuning_kernel_ = self.custom_tuning_kernel if hasattr(self, 'custom_tuning_kernel') else None
            tuning_basis = generate_basis(
                tuning_lengthscale, self.n_latent_bin, self.explained_variance_threshold_basis,
                include_bias=True, basis_type=self.basis_type, custom_kernel=custom_tuning_kernel_,
                legacy_fourth_root=getattr(self, 'legacy_fourth_root', True),
            )
        else:
            tuning_basis = self.tuning_basis
        
        if log_posterior_init is None:
            log_posterior_init, posterior_init = self.init_latent_posterior(y_.shape[0], key, **posterior_init_kwargs)
            key,_=jax.random.split(key,2)
        
        log_posterior_curr = log_posterior_init
        log_marginal_l = []
        m_step_res_l = {}
        params = self.params
        
        
        for i in tqdm.trange(n_iter,desc='EM',disable=not verboase):
            
            # M-step with optimizer state continuity
            m_res = self.m_step(params, y_, log_posterior_curr, tuning_basis, hyperparam, opt_state_curr=opt_state_curr)
            if i==0:
                m_step_res_l = {k:[] for k in m_res.keys()}
            for k in m_res.keys():
                if k not in ['params','opt_state']:  # Don't save params in history
                    m_step_res_l[k].append(m_res[k])
            
            params = m_res['params']
            # Update optimizer state for next iteration (if available)
            opt_state_curr = m_res.get('opt_state', None)
            
            tuning = self.get_tuning(params,hyperparam,tuning_basis)
            # E-step
            log_posterior_all,log_marginal_final,log_causal_posterior_all,log_one_step_predictive_marginals_allchunk,log_accumulated_joint_total,log_likelihood_all = self._decode_latent(y_,tuning,hyperparam,log_latent_transition_kernel_l,log_dynamics_transition_kernel,ma_neuron,ma_latent,likelihood_scale=likelihood_scale,n_time_per_chunk=n_time_per_chunk)

            log_posterior_curr = logsumexp(log_posterior_all,axis=1) # sum over the dynamics dimension; get log posterior over latent
            log_marginal_l.append(log_marginal_final)

            if i % save_every == 0:
                log_posterior_all_saved.append(log_posterior_all)
                params_saved.append(params)
                tuning_saved.append(tuning)
                log_marginal_saved.append(log_marginal_final)
                iter_saved.append(i)
        
        # update attributes
        self.params = params
        self.tuning = tuning
        
        self.log_marginal_final = log_marginal_final
        
        self.log_latent_transition_kernel_l = log_latent_transition_kernel_l
        self.log_dynamics_transition_kernel = log_dynamics_transition_kernel
        self.tuning_basis = tuning_basis

        posterior = np.exp(log_posterior_all) # n_time x n_dynamics x n_latent
        posterior_latent_marg = posterior.sum(axis=1)
        posterior_dynamics_marg = posterior.sum(axis=2)
        if isinstance(y,nap.TsdFrame):
            posterior_latent_marg = nap.TsdFrame(d=posterior_latent_marg,t=y.t)
            posterior_dynamics_marg = nap.TsdFrame(d=posterior_dynamics_marg,t=y.t)
        

        em_res = {'log_posterior_all_saved':log_posterior_all_saved,
                  'log_posterior_init':log_posterior_init,
                  'params_saved':params_saved,
                  'tuning_saved':tuning_saved,
                  'iter_saved':iter_saved,
                  'params':params,
                  'tuning':tuning,
                  'log_posterior_final':log_posterior_all,
                  'log_marginal':log_marginal_final,
                  'log_marginal_l':log_marginal_l,
                  'log_marginal_saved':log_marginal_saved,
                  'posterior':posterior,
                  'posterior_latent_marg':posterior_latent_marg,
                  'posterior_dynamics_marg':posterior_dynamics_marg,
                  'm_step_res_l':m_step_res_l,
                #   'log_posterior_curr_next_joint_all':log_posterior_curr_next_joint_all, # from this, transition can be derived
                  }
        return em_res

    def set_custom_transition_kernel(self, custom_transition_kernel):
        """
        Convenience setter so a pickled/restored model can swap transition behavior without re-init.
        For jump models, this is a n_latent x n_latent transition matrix used for the "move" latent kernel.

        Side-effect: updates cached `log_latent_transition_kernel_l` and `log_dynamics_transition_kernel`.
        """
        self.custom_transition_kernel = custom_transition_kernel
        return self

    
    def predict_expected_rate(self,post_latent_marg,tuning=None): #[[careful about multiD]]
        '''
        predict expected firing rate, expectation over latent posterior
        post_latent_marg: n_time x n_latent
        tuning: n_latent x n_neuron
        return: n_time x n_neuron
        '''
        if tuning is None:
            tuning = self.tuning         
        
        if isinstance(post_latent_marg,nap.TsdFrame):
            post_latent_marg_val = post_latent_marg.d
        else:
            post_latent_marg_val = post_latent_marg
        rate=jnp.einsum('pn,tp->tn',tuning,post_latent_marg_val)
        if isinstance(post_latent_marg,nap.TsdFrame):
            rate = nap.TsdFrame(d=rate,t=post_latent_marg.t)
        return rate
        

            






        


class PoissonGPLVMJump1D(AbstractGPLVMJump1D):
    """Poisson GPLVM with jumps.
    The latent governs firing rate; the dynamics governs the transition probabilities between the latent states;
    """
    
    # def __init__(self, n_neuron, param_prior_std=1.0,  **kwargs):
    #     super().__init__(n_neuron, **kwargs)
    #     self.param_prior_std = param_prior_std
    #     # Store default M-step optimization configuration
        
    
    def __getstate__(self):
        """Custom pickling - exclude the JIT function"""
        state = self.__dict__.copy()
        # Remove the unpicklable JIT function
        state['adam_runner'] = None
        state['opt_state_init_fun'] = None
        return state
    
    def __setstate__(self, state):
        """Custom unpickling - restore state, JIT function will be recreated in fit_em"""
        super().__setstate__(state)
        d = object.__getattribute__(self, "__dict__")

        d.setdefault("legacy_fourth_root", True)
        # Backward-compat defaults (older pickles may not have these)
        if "custom_tuning_kernel" not in d:
            d["custom_tuning_kernel"] = None
        if "basis_type" not in d:
            d["basis_type"] = "rbf"
        if ("possible_latent_bin" not in d) and ("n_latent_bin" in d):
            d["possible_latent_bin"] = jnp.arange(self.n_latent_bin)
        if "possible_dynamics" not in d:
            d["possible_dynamics"] = jnp.arange(2)
        if ("ma_neuron_default" not in d) and ("n_neuron" in d):
            d["ma_neuron_default"] = jnp.ones(self.n_neuron)
        if ("ma_latent_default" not in d) and ("n_latent_bin" in d):
            d["ma_latent_default"] = jnp.ones(self.n_latent_bin)
        if ("tuning_basis" not in d) and ("tuning_lengthscale" in d) and ("n_latent_bin" in d):
            d["tuning_basis"] = generate_basis(
                self.tuning_lengthscale,
                self.n_latent_bin,
                getattr(self, "explained_variance_threshold_basis", 0.999),
                include_bias=True,
                basis_type=getattr(self, "basis_type", "rbf"),
                custom_kernel=getattr(self, "custom_tuning_kernel", None),
                legacy_fourth_root=self.legacy_fourth_root,
            )
            d["n_basis"] = d["tuning_basis"].shape[1]

        # Transition-kernel property backward-compat + cached log matrices
        self._post_unpickle_fixup_transition_cache()

    def loglikelihood(self,y,ypred,hyperparam):
        return jax.scipy.stats.poisson.logpmf(y,ypred+1e-40)

    def get_tuning(self,params,hyperparam,tuning_basis):
        tuning = fth.get_tuning_softplus(params,tuning_basis)
        return tuning
        

    def _decode_latent(self,y,tuning,hyperparam,log_latent_transition_kernel_l,log_dynamics_transition_kernel,ma_neuron,ma_latent=None,likelihood_scale=1.,n_time_per_chunk=10000):
        '''
        decode the latent and dynamics
        y: observed data, spike counts here; n_time x n_neuron

        log_latent_transition_kernel_l: n_dynamics x n_latent x n_latent
        log_dynamics_transition_kernel: n_dynamics x n_dynamics
        '''
        log_acausal_posterior_all,log_marginal_final,log_causal_posterior_all,log_one_step_predictive_marginals_allchunk,log_accumulated_joint_total,log_likelihood_all = decoder.smooth_all_step_combined_ma_chunk(y,tuning,hyperparam,log_latent_transition_kernel_l,log_dynamics_transition_kernel,ma_neuron,ma_latent,likelihood_scale=likelihood_scale,n_time_per_chunk=n_time_per_chunk,observation_model='poisson')
        return log_acausal_posterior_all,log_marginal_final,log_causal_posterior_all,log_one_step_predictive_marginals_allchunk,log_accumulated_joint_total,log_likelihood_all

    def decode_latent_naive_bayes(self,y,tuning=None,hyperparam={},ma_neuron=None,ma_latent=None,likelihood_scale=1.,n_time_per_chunk=10000,dt_l=1.,t_l=None):
        '''
        decode the latent using naive bayes, not temporal smoothing; wrapper of decoder.get_naive_bayes_ma_chunk, conveniently making many arguments optional
        '''
        return super(PoissonGPLVMJump1D,self).decode_latent_naive_bayes(y,tuning=tuning,hyperparam=hyperparam,ma_neuron=ma_neuron,ma_latent=ma_latent,likelihood_scale=likelihood_scale,n_time_per_chunk=n_time_per_chunk,dt_l=dt_l,observation_model='poisson',t_l=t_l)

    def sample_y(self,latent_l,hyperparam={},tuning=None,dt=1.,key=jax.random.PRNGKey(10)):
        if tuning is None:
            tuning = self.tuning
        rate = tuning[latent_l,:]
        
        spk_sim=jax.random.poisson(key,rate * dt)
        return spk_sim
    
    def m_step(self, param_curr, y, log_posterior_curr, tuning_basis, hyperparam, opt_state_curr=None):
        '''
        m-step with optimizer state continuity
        opt_state_curr: Previous optimizer state (initialized in fit_em)
        '''
        y_weighted,t_weighted = fth.get_statistics(log_posterior_curr,y)
        
        # Run Adam optimization with provided state
        adam_res = self.adam_runner(
            param_curr, opt_state_curr, hyperparam, tuning_basis, y_weighted, t_weighted
        )
        
        # Trim histories outside JIT to avoid shape issues
        n_iter = adam_res['n_iter']
        loss_history_trimmed = adam_res['loss_history'][:n_iter]
        error_history_trimmed = adam_res['error_history'][:n_iter]
        
        # Return trimmed histories + updated optimizer state
        m_step_res = {'params': adam_res['params'], 
                     'opt_state': adam_res['opt_state'],  # Return updated state
                     'n_iter': adam_res['n_iter'], 
                     'final_loss': adam_res['final_loss'], 
                     'final_error': adam_res['final_error'],
                     'loss_history': loss_history_trimmed,
                     'error_history': error_history_trimmed}
        return m_step_res

    def fit_em(self, y, hyperparam={}, key=jax.random.PRNGKey(0),
               n_iter=20, log_posterior_init=None, ma_neuron=None, ma_latent=None, 
               n_time_per_chunk=10000, dt=1., likelihood_scale=1.,
               save_every=None, 
               m_step_step_size=0.01, m_step_maxiter=1000, m_step_tol=1e-6,
               **kwargs):
        hyperparam_ = hyperparam.copy() # don't mutate the original hyperparam otherwise weird things can happen
        hyperparam_['param_prior_std'] = hyperparam_.get('param_prior_std', self.param_prior_std)
        hyperparam_['smoothness_penalty'] = hyperparam_.get('smoothness_penalty', self.smoothness_penalty)
        # print('from subclass fit_em')
        # print(hyperparam_)
        # create the adam runner
        self.adam_runner,self.opt_state_init_fun = fth.make_adam_runner(
            fth.poisson_m_step_objective_smoothness if self.basis_type == 'bspline' else fth.poisson_m_step_objective, 
            step_size=m_step_step_size, 
            maxiter=m_step_maxiter, 
            tol=m_step_tol
        )
        opt_state_curr = self.opt_state_init_fun(self.params)
        em_res = super(PoissonGPLVMJump1D, self).fit_em(y, hyperparam=hyperparam_, key=key, n_iter=n_iter, log_posterior_init=log_posterior_init, ma_neuron=ma_neuron, ma_latent=ma_latent, n_time_per_chunk=n_time_per_chunk, dt=dt, likelihood_scale=likelihood_scale, save_every=save_every, opt_state_curr=opt_state_curr,**kwargs)
        return em_res


class GaussianGPLVMJump1D(AbstractGPLVMJump1D):
    """Gaussian GPLVM with jumps.
    The latent governs firing rate; the dynamics governs the transition probabilities between the latent states;
    """
    def __init__(self,n_neuron,noise_std=0.5,**kwargs):
        super(GaussianGPLVMJump1D,self).__init__(n_neuron,**kwargs)
        self.noise_std = noise_std
        
    def loglikelihood(self,y,ypred,hyperparam):
        return jax.scipy.stats.norm.logpdf(y,ypred,hyperparam['noise_std'])
    
    def get_tuning(self,params,hyperparam,tuning_basis):
        tuning = fth.get_tuning_linear(params,tuning_basis)
        return tuning
        

    def _decode_latent(self,y,tuning,hyperparam,log_latent_transition_kernel_l,log_dynamics_transition_kernel,ma_neuron,ma_latent=None,likelihood_scale=1.,n_time_per_chunk=10000):
        '''
        decode the latent and dynamics
        y: observed data, spike counts here; n_time x n_neuron

        log_latent_transition_kernel_l: n_dynamics x n_latent x n_latent
        log_dynamics_transition_kernel: n_dynamics x n_dynamics
        '''
        log_acausal_posterior_all,log_marginal_final,log_causal_posterior_all,log_one_step_predictive_marginals_allchunk,log_accumulated_joint_total,log_likelihood_all = decoder.smooth_all_step_combined_ma_chunk(y,tuning,hyperparam,log_latent_transition_kernel_l,log_dynamics_transition_kernel,ma_neuron,ma_latent,likelihood_scale=likelihood_scale,n_time_per_chunk=n_time_per_chunk,observation_model='gaussian')
        return log_acausal_posterior_all,log_marginal_final,log_causal_posterior_all,log_one_step_predictive_marginals_allchunk,log_accumulated_joint_total,log_likelihood_all

    def decode_latent(self,y,tuning=None,hyperparam={},ma_neuron=None,ma_latent=None,
                      likelihood_scale=1.,n_time_per_chunk=10000,
                      custom_transition_kernel=None):
        hyperparam_ = hyperparam.copy() # don't mutate the original hyperparam otherwise weird things can happen
        hyperparam_['noise_std'] = hyperparam_.get('noise_std',self.noise_std)
        return super(GaussianGPLVMJump1D,self).decode_latent(
            y,tuning=tuning,hyperparam=hyperparam_,ma_neuron=ma_neuron,ma_latent=ma_latent,
            likelihood_scale=likelihood_scale,n_time_per_chunk=n_time_per_chunk,
            custom_transition_kernel=custom_transition_kernel)
    
    def decode_latent_naive_bayes(self,y,tuning=None,hyperparam={},ma_neuron=None,ma_latent=None,likelihood_scale=1.,n_time_per_chunk=10000,dt_l=1.,t_l=None):
        hyperparam_ = hyperparam.copy() # don't mutate the original hyperparam otherwise weird things can happen
        hyperparam_['noise_std'] = hyperparam_.get('noise_std',self.noise_std)
        return super(GaussianGPLVMJump1D,self).decode_latent_naive_bayes(y,tuning=tuning,hyperparam=hyperparam_,ma_neuron=ma_neuron,ma_latent=ma_latent,likelihood_scale=likelihood_scale,n_time_per_chunk=n_time_per_chunk,dt_l=dt_l,observation_model='gaussian',t_l=t_l)

    def sample_y(self,latent_l,hyperparam={},tuning=None,dt=1.,key=jax.random.PRNGKey(10)):
        if tuning is None:
            tuning = self.tuning
        noise_std = hyperparam.get('noise_std',self.noise_std)
        rate = tuning[latent_l,:] * dt
        noise_std = noise_std * jnp.sqrt(dt)
        spk_sim=jax.random.normal(key,shape=rate.shape) * noise_std + rate
        return spk_sim
    
    def m_step(self, param_curr, y, log_posterior_curr, tuning_basis, hyperparam, opt_state_curr=None):
        '''
        m-step (Gaussian case doesn't use optimizer state)
        '''
        y_weighted,t_weighted = fth.get_statistics(log_posterior_curr,y)
        params_new = fth.gaussian_m_step_analytic(hyperparam,tuning_basis,y_weighted,t_weighted)
        m_step_res = {'params':params_new,'opt_state':None}
        return m_step_res

    def fit_em(self,y,hyperparam={},key=jax.random.PRNGKey(0),
                    n_iter=20,
                      log_posterior_init=None,ma_neuron=None,ma_latent=None,n_time_per_chunk=10000,dt=1.,likelihood_scale=1.,
                      save_every=None,
                      **kwargs):
        hyperparam_ = hyperparam.copy() # don't mutate the original hyperparam otherwise weird things can happen
        hyperparam_['noise_std'] = hyperparam_.get('noise_std',self.noise_std)
        hyperparam_['param_prior_std'] = hyperparam_.get('param_prior_std',self.param_prior_std)
        em_res=super(GaussianGPLVMJump1D,self).fit_em(y,hyperparam=hyperparam_,key=key,n_iter=n_iter,log_posterior_init=log_posterior_init,ma_neuron=ma_neuron,ma_latent=ma_latent,n_time_per_chunk=n_time_per_chunk,dt=dt,likelihood_scale=likelihood_scale,save_every=save_every,**kwargs)
        return em_res


class PoissonGPLVM1D(AbstractGPLVM1D):
    """Poisson GPLVM with latent-only (no dynamics).
    The latent governs firing rate with smooth temporal transitions.
    """
    
    def __getstate__(self):
        """Custom pickling - exclude the JIT function"""
        state = self.__dict__.copy()
        # Remove the unpicklable JIT function
        state['adam_runner'] = None
        state['opt_state_init_fun'] = None
        return state
    
    def __setstate__(self, state):
        """Custom unpickling - restore state, JIT function will be recreated in fit_em"""
        super().__setstate__(state)
        d = object.__getattribute__(self, "__dict__")

        d.setdefault("legacy_fourth_root", True)
        # Backward-compat defaults (older pickles may not have these)
        if "custom_tuning_kernel" not in d:
            d["custom_tuning_kernel"] = None
        if "basis_type" not in d:
            d["basis_type"] = "rbf"
        if ("possible_latent_bin" not in d) and ("n_latent_bin" in d):
            d["possible_latent_bin"] = jnp.arange(self.n_latent_bin)
        if ("ma_neuron_default" not in d) and ("n_neuron" in d):
            d["ma_neuron_default"] = jnp.ones(self.n_neuron)
        if ("ma_latent_default" not in d) and ("n_latent_bin" in d):
            d["ma_latent_default"] = jnp.ones(self.n_latent_bin)
        if ("tuning_basis" not in d) and ("tuning_lengthscale" in d) and ("n_latent_bin" in d):
            d["tuning_basis"] = generate_basis(
                self.tuning_lengthscale,
                self.n_latent_bin,
                getattr(self, "explained_variance_threshold_basis", 0.999),
                include_bias=True,
                basis_type=getattr(self, "basis_type", "rbf"),
                custom_kernel=getattr(self, "custom_tuning_kernel", None),
                legacy_fourth_root=self.legacy_fourth_root,
            )
            d["n_basis"] = d["tuning_basis"].shape[1]

        # Transition-kernel property backward-compat + cached log matrices
        self._post_unpickle_fixup_transition_cache()

    def loglikelihood(self, y, ypred, hyperparam):
        return jax.scipy.stats.poisson.logpmf(y, ypred+1e-40)

    def get_tuning(self, params, hyperparam, tuning_basis):
        tuning = fth.get_tuning_softplus(params, tuning_basis)
        return tuning
        
    def _decode_latent(self, y, tuning, hyperparam, log_latent_transition_kernel, ma_neuron, 
                      ma_latent=None, likelihood_scale=1., n_time_per_chunk=10000):
        '''
        decode the latent (no dynamics)
        y: observed data, spike counts here; n_time x n_neuron
        log_latent_transition_kernel: n_latent x n_latent
        '''
        log_acausal_posterior_all, log_marginal_final, log_causal_posterior_all, log_one_step_predictive_marginals_allchunk, log_accumulated_joint_total, log_likelihood_all = decoder_latent.smooth_all_step_combined_ma_chunk_latent(
            y, tuning, hyperparam, log_latent_transition_kernel, ma_neuron, ma_latent, 
            likelihood_scale=likelihood_scale, n_time_per_chunk=n_time_per_chunk, observation_model='poisson')
        return log_acausal_posterior_all, log_marginal_final, log_causal_posterior_all, log_one_step_predictive_marginals_allchunk, log_accumulated_joint_total, log_likelihood_all

    def decode_latent_naive_bayes(self, y, tuning=None, hyperparam={}, ma_neuron=None, ma_latent=None, 
                                 likelihood_scale=1., n_time_per_chunk=10000, dt_l=1.,t_l=None):
        '''
        decode the latent using naive bayes, not temporal smoothing
        '''
        return super(PoissonGPLVM1D, self).decode_latent_naive_bayes(
            y, tuning=tuning, hyperparam=hyperparam, ma_neuron=ma_neuron, ma_latent=ma_latent, 
            likelihood_scale=likelihood_scale, n_time_per_chunk=n_time_per_chunk, dt_l=dt_l, 
            observation_model='poisson',t_l=t_l)

    def sample_y(self, latent_l, hyperparam={}, tuning=None, dt=1., key=jax.random.PRNGKey(10)):
        if tuning is None:
            tuning = self.tuning
        rate = tuning[latent_l, :]
        spk_sim = jax.random.poisson(key, rate * dt)
        return spk_sim
    
    def m_step(self, param_curr, y, log_posterior_curr, tuning_basis, hyperparam, opt_state_curr=None):
        '''
        m-step with optimizer state continuity
        '''
        y_weighted, t_weighted = fth.get_statistics(log_posterior_curr, y)
        
        # Run Adam optimization with provided state
        adam_res = self.adam_runner(
            param_curr, opt_state_curr, hyperparam, tuning_basis, y_weighted, t_weighted
        )
        
        # Trim histories outside JIT to avoid shape issues
        n_iter = adam_res['n_iter']
        loss_history_trimmed = adam_res['loss_history'][:n_iter]
        error_history_trimmed = adam_res['error_history'][:n_iter]
        
        # Return trimmed histories + updated optimizer state
        m_step_res = {
            'params': adam_res['params'], 
            'opt_state': adam_res['opt_state'],  # Return updated state
            'n_iter': adam_res['n_iter'], 
            'final_loss': adam_res['final_loss'], 
            'final_error': adam_res['final_error'],
            'loss_history': loss_history_trimmed,
            'error_history': error_history_trimmed
        }
        return m_step_res

    def fit_em(self, y, hyperparam={}, key=jax.random.PRNGKey(0), n_iter=20, log_posterior_init=None, 
               ma_neuron=None, ma_latent=None, n_time_per_chunk=10000, dt=1., likelihood_scale=1.,
               save_every=None, m_step_step_size=0.01, m_step_maxiter=1000, m_step_tol=1e-6,
               **kwargs):
        hyperparam_ = hyperparam.copy() # don't mutate the original hyperparam otherwise weird things can happen
        hyperparam_['param_prior_std'] = hyperparam_.get('param_prior_std', self.param_prior_std)
        hyperparam_['smoothness_penalty'] = hyperparam_.get('smoothness_penalty', self.smoothness_penalty)
        # create the adam runner
        self.adam_runner, self.opt_state_init_fun = fth.make_adam_runner(
            fth.poisson_m_step_objective_smoothness if self.basis_type == 'bspline' else fth.poisson_m_step_objective, 
            step_size=m_step_step_size, 
            maxiter=m_step_maxiter, 
            tol=m_step_tol
        )
        opt_state_curr = self.opt_state_init_fun(self.params)
        em_res = super(PoissonGPLVM1D, self).fit_em(
            y, hyperparam=hyperparam_, key=key, n_iter=n_iter, log_posterior_init=log_posterior_init, 
            ma_neuron=ma_neuron, ma_latent=ma_latent, n_time_per_chunk=n_time_per_chunk, dt=dt, 
            likelihood_scale=likelihood_scale, save_every=save_every, opt_state_curr=opt_state_curr, **kwargs)
        return em_res


class GaussianGPLVM1D(AbstractGPLVM1D):
    """Gaussian GPLVM with latent-only (no dynamics).
    The latent governs mean with smooth temporal transitions.
    """
    def __init__(self, n_neuron, noise_std=0.5, **kwargs):
        super(GaussianGPLVM1D, self).__init__(n_neuron, **kwargs)
        self.noise_std = noise_std
        
    def loglikelihood(self, y, ypred, hyperparam):
        return jax.scipy.stats.norm.logpdf(y, ypred, hyperparam['noise_std'])
    
    def get_tuning(self, params, hyperparam, tuning_basis):
        tuning = fth.get_tuning_linear(params, tuning_basis)
        return tuning
        
    def _decode_latent(self, y, tuning, hyperparam, log_latent_transition_kernel, ma_neuron, 
                      ma_latent=None, likelihood_scale=1., n_time_per_chunk=10000):
        '''
        decode the latent (no dynamics)
        y: observed data; n_time x n_neuron
        log_latent_transition_kernel: n_latent x n_latent
        '''
        log_acausal_posterior_all, log_marginal_final, log_causal_posterior_all, log_one_step_predictive_marginals_allchunk, log_accumulated_joint_total, log_likelihood_all = decoder_latent.smooth_all_step_combined_ma_chunk_latent(
            y, tuning, hyperparam, log_latent_transition_kernel, ma_neuron, ma_latent, 
            likelihood_scale=likelihood_scale, n_time_per_chunk=n_time_per_chunk, observation_model='gaussian')
        return log_acausal_posterior_all, log_marginal_final, log_causal_posterior_all, log_one_step_predictive_marginals_allchunk, log_accumulated_joint_total, log_likelihood_all

    def decode_latent(self, y, tuning=None, hyperparam={}, ma_neuron=None, ma_latent=None, 
                     likelihood_scale=1., n_time_per_chunk=10000,
                     custom_transition_kernel=None):
        hyperparam_ = hyperparam.copy() # don't mutate the original hyperparam otherwise weird things can happen
        hyperparam_['noise_std'] = hyperparam_.get('noise_std', self.noise_std)
        return super(GaussianGPLVM1D, self).decode_latent(
            y, tuning=tuning, hyperparam=hyperparam_, ma_neuron=ma_neuron, ma_latent=ma_latent, 
            likelihood_scale=likelihood_scale, n_time_per_chunk=n_time_per_chunk,
            custom_transition_kernel=custom_transition_kernel)
    
    def decode_latent_naive_bayes(self, y, tuning=None, hyperparam={}, ma_neuron=None, ma_latent=None, 
                                 likelihood_scale=1., n_time_per_chunk=10000, dt_l=1.,t_l=None):
        hyperparam_ = hyperparam.copy() # don't mutate the original hyperparam otherwise weird things can happen
        hyperparam_['noise_std'] = hyperparam_.get('noise_std', self.noise_std)
        return super(GaussianGPLVM1D, self).decode_latent_naive_bayes(
            y, tuning=tuning, hyperparam=hyperparam_, ma_neuron=ma_neuron, ma_latent=ma_latent, 
            likelihood_scale=likelihood_scale, n_time_per_chunk=n_time_per_chunk, dt_l=dt_l, 
            observation_model='gaussian',t_l=t_l)

    def sample_y(self, latent_l, hyperparam={}, tuning=None, dt=1., key=jax.random.PRNGKey(10)):
        if tuning is None:
            tuning = self.tuning
        noise_std = hyperparam.get('noise_std', self.noise_std)
        rate = tuning[latent_l, :] * dt
        noise_std = noise_std * jnp.sqrt(dt)
        spk_sim = jax.random.normal(key, shape=rate.shape) * noise_std + rate
        return spk_sim
    
    def m_step(self, param_curr, y, log_posterior_curr, tuning_basis, hyperparam, opt_state_curr=None):
        '''
        m-step (Gaussian case doesn't use optimizer state)
        '''
        y_weighted, t_weighted = fth.get_statistics(log_posterior_curr, y)
        params_new = fth.gaussian_m_step_analytic(hyperparam, tuning_basis, y_weighted, t_weighted)
        m_step_res = {'params': params_new, 'opt_state': None}
        return m_step_res

    def fit_em(self, y, hyperparam={}, key=jax.random.PRNGKey(0), n_iter=20,
               log_posterior_init=None, ma_neuron=None, ma_latent=None, n_time_per_chunk=10000, 
               dt=1., likelihood_scale=1., save_every=None, **kwargs):
        hyperparam_ = hyperparam.copy() # don't mutate the original hyperparam otherwise weird things can happen
        hyperparam_['noise_std'] = hyperparam_.get('noise_std', self.noise_std)
        hyperparam_['param_prior_std'] = hyperparam_.get('param_prior_std', self.param_prior_std)
        em_res = super(GaussianGPLVM1D, self).fit_em(
            y, hyperparam=hyperparam_, key=key, n_iter=n_iter, log_posterior_init=log_posterior_init, ma_neuron=ma_neuron, ma_latent=ma_latent, 
            n_time_per_chunk=n_time_per_chunk, dt=dt, likelihood_scale=likelihood_scale, save_every=save_every, **kwargs)
        return em_res
    
