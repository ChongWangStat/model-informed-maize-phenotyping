"""The two likelihood channels of the earlier, offset model (final_filter.run, final_filter.run_flat), kept for the model
comparison in data/model_variants.md. The frozen model of the article (final_filter_v9) uses loglik_lower,
loglik_located_mix and loglik_ground instead (final_filter_v5, final_filter_v8)."""
import numpy as np


def loglik_onesided(h, props, w, sig_short, s_noise, eps, s_out):
    """box tops lie at or below the tip: each proposal is the height minus a half-normal shortfall, plus noise and outliers."""
    d = h[:, None] - props[None, :]                     # >0 means proposal below the hypothesised tip
    sig = np.sqrt(sig_short**2 + s_noise**2)
    # half-normal on d >= 0 convolved with N(0, s_noise): approximate by a skewed kernel
    k_short = np.where(d >= 0, np.exp(-0.5 * (d / sig)**2) * 2 / (sig * np.sqrt(2*np.pi)),
                               np.exp(-0.5 * (d / s_noise)**2) * 2 / (sig * np.sqrt(2*np.pi)))
    k_out = np.exp(-0.5 * (d / s_out)**2) / (s_out * np.sqrt(2*np.pi))
    dens = (w[None, :] * ((1 - eps) * k_short + eps * k_out)).sum(1)
    return np.log(dens + 1e-12)


def loglik_located(h, ext, sig_e, eps, s_out):
    """the instance extent locates the tip: Gaussian with sd sig_e, plus outliers."""
    d = ext - h
    k = np.exp(-0.5*(d/sig_e)**2)/(sig_e*np.sqrt(2*np.pi))
    return np.log((1-eps)*k + eps*np.exp(-0.5*(d/s_out)**2)/(s_out*np.sqrt(2*np.pi)) + 1e-12)
