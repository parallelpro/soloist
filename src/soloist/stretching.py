import numpy as np 
import matplotlib.pyplot as plt 
from matplotlib.widgets import Slider

def make_fold(nu, ps, period, n_stack, n_element, idx, echelle_type="single", reverse=False):
    if echelle_type=='single':
        z = np.zeros([n_stack, n_element])
        base = np.linspace(0, period, n_element, endpoint=False) 
        for istack in range(n_stack):
            z[-istack-1,:] = np.interp(base, nu[idx[istack]:idx[istack+1]], ps[idx[istack]:idx[istack+1]], period=period)
    else:
        z = np.zeros([n_stack, 2*n_element])
        base = np.linspace(0, 2*period, 2*n_element, endpoint=False) 
        for istack in range(n_stack-1):
            if reverse:
                z[-istack-1,:] = np.r_[np.interp(base[:n_element], nu[idx[istack+1]:idx[istack+2]], ps[idx[istack+1]:idx[istack+2]], period=period),
                                       np.interp(base[:n_element], nu[idx[istack]:idx[istack+1]], ps[idx[istack]:idx[istack+1]], period=period,), ]
            else:
                z[-istack-1,:] = np.r_[np.interp(base[:n_element], nu[idx[istack]:idx[istack+1]], ps[idx[istack]:idx[istack+1]], period=period),
                                       np.interp(base[:n_element], nu[idx[istack+1]:idx[istack+2]], ps[idx[istack+1]:idx[istack+2]], period=period,), ]
    return base, z


def period_echelle(nu, ps, ΔΠ, tau=None, fmin=None, fmax=None, echelle_type='single', plot_with='imshow'):
    '''
    Generate a (stretched) period echelle plot used in asteroseismology.
    
    Parameters
    ----------
    nu : 1D array-like
        Frequencies in microhertz (μHz).
    ps : 1D array-like
        Power spectrum.
    ΔΠ : float
        Length of each stack in seconds (s).
    tau : 1D array-like, optional
        Stretched period in seconds (s). Defaults to unstretched period echelle.
    fmin : float, optional
        Minimum frequency to be plotted. Defaults to None.
    fmax : float, optional
        Maximum frequency to be plotted. Defaults to None.
    echelle_type : str, optional
        Type of echelle diagram, either 'single' or 'replicated'. Defaults to 'single'.
    plot_with : str, optional
        Plotting method, either 'imshow' or 'contour'. Defaults to 'imshow'.

    
    Returns
    -------
    z : 2D numpy.array
        Folded power spectrum.
    extent : list
        Edges of the plot in the format [left, right, bottom, top].
    x : 1D numpy.array
        x-coordinates. Only return when 'plot_with="contour"'.
    y : 1D numpy.array
        y-coodinates. Only return when 'plot_with="contour"'.

    Notes
    -----
    The function supports two types of plotting methods: 'imshow' for a fast rendering 
    suitable for interactive use, and 'contour' for a more accurate rendering suitable 
    for publication-quality plots. 'imshow' is also accurate if no stretching involved.

    Examples
    --------
    Example Usage 1:
    Using 'plt.imshow' for fast interactive plotting:
        z, ext = period_echelle(nu, ps, ΔΠ, tau=tau, fmin=numax-4*Dnu, fmax=numax+4*Dnu)
        plt.imshow(z, extent=ext, aspect='auto', interpolation='nearest')

    Example Usage 2:
    Using 'plt.contour' for accurate, publication-quality plotting:
        z, x, y = period_echelle(nu, ps, ΔΠ, tau=tau, fmin=numax-4*Dnu, fmax=numax+4*Dnu, plot_with='contour')
        plt.contour(x, y, z, cmap='gray_r', levels=500)

    '''

    if fmin is None: fmin=np.nanmin(nu)
    if fmax is None: fmax=np.nanmax(nu)

    if tau is None: tau=np.copy(1/(nu*1e-6))

    # trimming
    m = (nu > fmin) & (nu < fmax)
    nu, ps, tau = nu[m], ps[m], tau[m] 

    # find the loci (index) of turning points to define stack
    idx = np.unique(np.concatenate([[0], np.where(np.diff((tau)%ΔΠ) > 0)[0], [len(tau)-2]]))

    # define plotting elements
    resolution = np.median(np.abs(np.diff((1/(nu*1e-6)))))
    # number of vertical stacks
    n_stack = len(idx) - 1 
    # number of point per stack
    n_element = int(np.ceil(ΔΠ/resolution))

    # make z
    base, z = make_fold(tau, ps, ΔΠ, n_stack, n_element, idx, echelle_type=echelle_type, reverse=True)

    # format output
    if plot_with=='imshow':
        extent = (0, np.max(base), np.nanmin(nu), np.nanmax(nu)) 
        return z, extent
    elif plot_with=='contour':
        x = base
        y = np.array([np.median(nu[idx[istack]:idx[istack+1]]) for istack in range(n_stack)])
        z = np.repeat(z, 2, axis=0)
        yl = y - np.diff(y, prepend=y[0])/2
        yu = y + np.diff(y, append=y[-1])/2
        y = np.sort(np.array([yl, yu]).reshape(-1))[::-1]
        return z, x, y 
    else:
        return None



def frequency_echelle(nu, ps, Δν, f=None, fmin=None, fmax=None, echelle_type='single', plot_with='imshow'):
    '''
    Generate a (stretched) frequency echelle plot used in asteroseismology.
    
    Parameters
    ----------
    nu : 1D array-like
        Frequencies in microhertz (μHz).
    ps : 1D array-like
        Power spectrum.
    Δν : float
        Length of each stack in microhertz (μHz).
    f : 1D array-like, optional
        Stretched frequency in seconds (μHz). Defaults to unstretched frequency echelle.
    fmin : float, optional
        Minimum frequency to be plotted. Defaults to None.
    fmax : float, optional
        Maximum frequency to be plotted. Defaults to None.
    echelle_type : str, optional
        Type of echelle diagram, either 'single' or 'replicated'. Defaults to 'single'.
    plot_with : str, optional
        Plotting method, either 'imshow' or 'contour'. Defaults to 'imshow'.

    
    Returns
    -------
    z : 2D numpy.array
        Folded power spectrum.
    extent : list
        Edges of the plot in the format [left, right, bottom, top].
    x : 1D numpy.array
        x-coordinates. Only return when 'plot_with="contour"'.
    y : 1D numpy.array
        y-coodinates. Only return when 'plot_with="contour"'.

    Notes
    -----
    The function supports two types of plotting methods: 'imshow' for a fast rendering 
    suitable for interactive use, and 'contour' for a more accurate rendering suitable 
    for publication-quality plots. 'imshow' is also accurate if no stretching involved.

    Examples
    --------
    Example Usage 1:
    Using 'plt.imshow' for fast interactive plotting:
        z, ext = frequency_echelle(nu, ps, Δν, fmin=numax-4*Dnu, fmax=numax+4*Dnu)
        plt.imshow(z, extent=ext, aspect='auto', interpolation='nearest')

    Example Usage 2:
    Using 'plt.contour' for accurate, publication-quality plotting:
        z, x, y = frequency_echelle(nu, ps, Δν, fmin=numax-4*Dnu, fmax=numax+4*Dnu, plot_with='contour')
        plt.contour(x, y, z, cmap='gray_r', levels=500)

    '''

    if fmin is None: fmin=np.nanmin(nu)
    if fmax is None: fmax=np.nanmax(nu)

    if f is None: f=np.copy(nu)

    fmin = 1e-4 if fmin<Δν else fmin - (fmin % Δν)

    # trimming
    m = (nu > fmin) & (nu < fmax)
    nu, ps, f = nu[m], ps[m], f[m] 

    # find the loci (index) of turning points to define stack
    idx = np.unique(np.concatenate([[0], np.where(np.diff((f)%Δν) < 0)[0], [len(f)-2]]))

    # define plotting elements
    resolution = np.median(np.abs(np.diff(nu)))
    # number of vertical stacks
    n_stack = len(idx) - 1 
    # number of point per stack
    n_element = int(np.ceil(Δν/resolution))
    
    # make z
    base, z = make_fold(f, ps, Δν, n_stack, n_element, idx, echelle_type=echelle_type, reverse=False)

    # format output
    if plot_with=='imshow':
        extent = (0, np.max(base), np.nanmin(nu), np.nanmax(nu)) 
        return z, extent
    elif plot_with=='contour':
        x = base
        y = np.array([np.median(nu[idx[istack]:idx[istack+1]]) for istack in range(n_stack)])
        z = np.repeat(z, 2, axis=0)
        yl = y - np.diff(y, prepend=y[0])/2
        yu = y + np.diff(y, append=y[-1])/2
        y = np.sort(np.array([yl, yu]).reshape(-1))[::-1]
        return z, x, y 
    else:
        return None


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self

def make_ε_p(ν, p, constant_ε_p=False):
    if constant_ε_p:
        return p.ε_p
    else:
        return p.α_p *( (ν - p.νmax)/p.Δν )**2.0 + p.ε_p

def make_q(ν, p, constant_q=False):
    if constant_q:
        return p.q
    else:
        return p.q_k * (ν - p.νmax) + p.q

def make_f(ν, p, constant_q=False):
    Theta_g = np.pi*(p.ε_g - 1/(ν*1e-6)/p.ΔΠ1)
    return ν - p.Δν/np.pi * np.arctan( make_q(ν, p, constant_q=constant_q) / np.tan( Theta_g ))

def make_τ(ν, p, constant_q=False, constant_ε_p=False):
    Theta_p = np.pi*(ν/p.Δν - (1/2 + make_ε_p(ν, p, constant_ε_p=constant_ε_p) + p.d01))
    return 1/(ν*1e-6) + p.ΔΠ1/np.pi * np.arctan( make_q(ν, p, constant_q=constant_q) / np.tan(Theta_p) )

def make_f_echelle(ν, p, constant_q=False):
    f = make_f(ν, p, constant_q=constant_q)
    return f % p.Δν, ν

def make_τ_echelle(ν, p, constant_q=False, constant_ε_p=False):
    τ = make_τ(ν, p, constant_q=constant_q, constant_ε_p=constant_ε_p)
    return τ % p.ΔΠ1, ν

def make_ν_echelle(ν, p):
    return ν % p.Δν, ν

def make_P_echelle(ν, p):
    return (1e6/ν) % p.ΔΠ1, ν

def make_ν_g(ν, p):
    n = np.arange(np.floor(np.min(1e6/ν)/p.ΔΠ1)-1, np.floor(np.max(1e6/ν)/p.ΔΠ1), 1)
    return p.ΔΠ1 * (n + p.ε_g)

def make_ν_p(ν, p, constant_ε_p=False):
    n = np.arange(np.floor(np.min(ν)/p.Δν)-1, np.floor(np.max(ν)/p.Δν), 1)
    return p.Δν * (n + 1/2 + make_ε_p(p.Δν * (n + 1/2 + p.ε_p + p.d01), p, constant_ε_p=constant_ε_p) + p.d01)

def get_radial_as(ν, n, νmax,):
    nmax = np.interp(νmax, ν, n)
    coeff = np.polyfit(n, ν, 2)
    α_p = coeff[0]/coeff[1] / (1 + 2*nmax * coeff[0] / coeff[1])
    Δν = coeff[0] / α_p
    ε_p = coeff[2] / Δν - α_p * nmax**2.0
    return Δν, ε_p, α_p

def make_νg_as(ν, p):
    n = np.arange(np.floor(np.min(1e6/ν)/p.ΔΠ1)-1, np.floor(np.max(1e6/ν)/p.ΔΠ1), 1)
    return p.ΔΠ1 * (n + p.ε_g)

def make_νp_as(ν, p, constant_ε_p=False):
    n = np.arange(np.floor(np.min(ν)/p.Δν)-1, np.floor(np.max(ν)/p.Δν), 1)
    # return p.Δν * (n + 1/2 + p.ε_p + p.d01)
    return p.Δν * (n + 1/2 + make_ε_p(p.Δν * (n + 1/2 + p.ε_p + p.d01), p, constant_ε_p=constant_ε_p) + p.d01)

def make_fp(ν, p):
    Theta_g = np.pi*(p.ε_g - 1/(ν*1e-6)/p.ΔΠ1)
    cot = np.tan(Theta_g)**-1.
    csc = 1/np.sin(Theta_g)
    c = 1e6
    num = p.Δν*(cot*p.q - c*np.pi*csc**2.*make_q(ν, p)/(ν**2.*p.ΔΠ1))
    den = np.pi*(1 + cot**2. * make_q(ν, p)**2.)
    return 1 - num/den

def make_fpp(ν, p):
    Theta_g = np.pi*(p.ε_g - 1/(ν*1e-6)/p.ΔΠ1)
    cot = np.tan(Theta_g)**-1.
    csc = 1/np.sin(Theta_g)
    c = 1e6
    # q = make_q(ν, p)

    term1 = (1 / (ν**4 * p.ΔΠ1**2)) * 2 * c**2 * np.pi**2
    # term2_common = c / (ν * p.ΔΠ1) - p.ε_g
    term2 = cot * csc**2
    term3 = make_q(ν, p)
    term4 = - (2 * c * np.pi * csc**2 * p.q_k) / (ν**2 * p.ΔΠ1)
    term5 = + (2 * c * np.pi * csc**2 * term3) / (ν**3 * p.ΔΠ1)
    term6 = 1 + cot**2 * term3**2
    
    first_half = -((p.Δν * (term1 * term2 * term3 + term4 + term5)) / (np.pi * term6))
    
    term7 = p.Δν * (cot * p.q_k - (c * np.pi * csc**2 * term3) / (ν**2 * p.ΔΠ1))
    term8 = 2 * cot**2 * p.q_k * term3 - 1 / (ν**2 * p.ΔΠ1) * 2 * c * np.pi * cot * csc**2 * term3**2
    term9 = 1 + cot**2 * term3**2
    
    second_half = term7 * term8 / (np.pi * term9**2)
    
    return first_half + second_half


class interact_echelle():
    def __init__(self, p, nu=None, ps=None, show_vlines=False):

        self.p = p # AttrDict({'ΔΠ1': 84.84, 'q': 0.31, 'q_k':0., 'Δν':17.277, 'ε_p':0.289, 'ε_g':0.7, 'd01': 0.00, 'α_p': 0., 'νmax':0.})

        self.flag_spectra = False # an array of l=1 π mode frequencies

        if (nu is not None) and (ps is not None):
            self.nu = nu
            self.ps = ps
            self.flag_spectra = True 
        
        self.show_vlines = show_vlines

        return None
    
    def make_spectrum_echelles(self, nu, ps, p):
        echelle_kwargs = {'echelle_type':'replicated', 'plot_with':'imshow'}
        return frequency_echelle(nu, ps, p.Δν, **echelle_kwargs)

    def make_vlines(self, params):
        return ((params.ε_p%1)*params.Δν, (params.ε_p%1 + 1)*params.Δν), \
            (((params.ε_p+0.5)%1)*params.Δν - params.δν01, ((params.ε_p+0.5)%1 + 1)*params.Δν - params.δν01), \
            ((params.ε_p%1)*params.Δν - params.δν02, (params.ε_p%1 + 1)*params.Δν - params.δν02), \
            (((params.ε_p+0.5)%1)*params.Δν - params.δν03, ((params.ε_p+0.5)%1 + 1)*params.Δν - params.δν03)
    
    def make(self):

        fig, ax = plt.subplots(figsize=[8,8], nrows=2, ncols=1, squeeze=False)
        ax = ax.reshape(-1)

        # initialize plots
        if self.flag_spectra:
            z, ext = self.make_spectrum_echelles(self.nu, self.ps, self.p)
            images = [ax[0].imshow(z, extent=ext, aspect='auto', interpolation='nearest', cmap='gray_r'),
                      ax[1].plot(np.linspace(0, 2*self.p.Δν, z.shape[1]), np.sum(z, axis=0), lw=2)[0]]

        if self.show_vlines:
            vlines = []
            for i, vals in enumerate(self.make_vlines(self.p)):
                vlines.append([ax[0].axvline(val, color=f'C{i}', linestyle=':', alpha=0.5) for val in vals] + [ax[1].axvline(val, color=f'C{i}', linestyle=':', alpha=0.5) for val in vals])

        # labels and stuff
        ax[0].set_ylabel(f'ν [μHz]') # ax[0].set_xlabel(f"ν mod Δν [μHz]"); 
        ax[1].set_xlabel(f"ν mod Δν [μHz]"); ax[1].set_ylabel(f'Collapsed Power')

        ax[0].set_xlim(0, 2*self.p.Δν); 
        ax[1].set_xlim(0, 2*self.p.Δν);

        # adjust the main plot to make room for the sliders
        fig.subplots_adjust(bottom=0.30)

        # make horizontal sliders to control the parameters
        xstart, width, height, ystart = 0.15, 0.7, 0.025, 0.05

        Δν_slider = Slider(ax=fig.add_axes([xstart, ystart+0*0.04, width, height]), label="Δν",valmin=self.p.Δν*0.9,valmax=self.p.Δν*1.1,valinit=self.p.Δν)
        ε_p_slider = Slider(ax=fig.add_axes([xstart, ystart+1*0.04, width, height]), label="ε_p",valmin=0.,valmax=2.0,valinit=self.p.ε_p)
        δν01_slider = Slider(ax=fig.add_axes([xstart, ystart+2*0.04, width, height]), label="δν01",valmin=-6,valmax=6,valinit=self.p.δν01)
        δν02_slider = Slider(ax=fig.add_axes([xstart, ystart+3*0.04, width, height]), label="δν02",valmin=-2,valmax=14.0,valinit=self.p.δν02)
        δν03_slider = Slider(ax=fig.add_axes([xstart, ystart+4*0.04, width, height]), label="δν03",valmin=0.,valmax=30.0,valinit=self.p.δν03)

        # define the function to be called anytime a slider's value changes
        def update(val):
            pu = AttrDict({ 'Δν': Δν_slider.val, 'ε_p':  ε_p_slider.val, 'δν01':  δν01_slider.val, 'δν02':  δν02_slider.val, 'δν03':  δν03_slider.val, })

            # modify plots
            if self.flag_spectra:
                z, ext = self.make_spectrum_echelles(self.nu, self.ps, pu)
                images[0].set(array=z, extent=ext)
                images[1].set_xdata(np.linspace(0, 2*pu.Δν, z.shape[1]))
                images[1].set_ydata(np.sum(z, axis=0))

            if self.show_vlines:
                for i, vals in enumerate(self.make_vlines(pu)):
                    vlines[i][0].set_xdata([vals[0], vals[0]])
                    vlines[i][1].set_xdata([vals[1], vals[1]])
                    vlines[i][2].set_xdata([vals[0], vals[0]])
                    vlines[i][3].set_xdata([vals[1], vals[1]])

            ax[0].set_xlim(0, 2*pu.Δν);
            ax[1].set_xlim(0, 2*pu.Δν);

            fig.canvas.draw_idle()

        # register the update function with each slider
        for slider in [Δν_slider, ε_p_slider, δν01_slider, δν02_slider, δν03_slider]:
            slider.on_changed(update)

        plt.show()

        return