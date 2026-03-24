import matplotlib.pyplot as plt
import numpy as np
import matplotlib.lines as mlines


def contour_figure(formation, formation_index, data, fig_param, plot_param=None, add_latitudes=False, lats=None, vmax=None):
    """
    A helper function to make a the 4 by 4 contour figures

    Parameters
    ----------
    formation : namedtuple
        tuple with information from the formation needed for the
        plots. dae, a, and domega.

    formation_index : tuple
        the formation index to use

    data : list
        first item is x data, second is y data, third is z data

    fig_param : dict
       Dictionary of kwargs to pass to plt.subplots

    plot_param: dict
       contour key contains a dictionary of parameters passed to contour_plotter as cotour_param and key axes as axes_param

    Returns
    -------
    matplotlib.figure.Figure
        the figure
    """
    if plot_param is None:
        plot_param = {}
        plot_param["contour"] = {
            "cmap": "seismic",
        }
        plot_param["axes"] = {
            "add_title": True,
            "title": None,
            "add_xlabel": None,
            "xlabel": "Incident angle /°",
            "add_ylabel": None,
            "ylabel": "Mean argument of latitude /°",
            "y_major_locator": plt.MultipleLocator(180 / 2),
            "y_minor_locator": plt.MultipleLocator(180 / 2),
        }

    contour_params = plot_param["contour"]
    axes_params = plot_param["axes"]
    colorbar_params = plot_param["colorbar"]
    yaxis_formatter = plot_param["yaxis_formatter"]

 
    fig, ax = plt.subplots(1, 1, **fig_param, )
    
    title = create_plot_title(formation, formation_index)
    z = data[2][:, :, formation_index]
    axes_params["title"] = title
    axes_params["add_xlabel"] = True
    axes_params["add_ylabel"] = True
    cf = contour_plotter(ax, (data[0], data[1], z), contour_params, axes_params, yaxis_formatter)
    
    if vmax is not None:
        cf.set_clim(vmax=vmax)
    
    fig.colorbar(cf, ax=ax, **colorbar_params)
    if add_latitudes:
        CS = ax.contour(
            data[0],
            data[1],
            lats,
            colors=("w",),
            linewidths=(0.6,),
            linestyles=("dashdot",),
        )
        ax.clabel(
            CS,
            fmt="%2.1f",
            fontsize=10,
            rightside_up=True,
            inline=True,
            inline_spacing=15,
        )
    legends = []
    
    if add_latitudes:
        white_line = mlines.Line2D([], [], color='w', linestyle='dashdot', markersize=15, label='Latitude (°)')
        legends += [white_line]
    if legends:        
        fig.legend(handles=legends, frameon=True, facecolor="grey", loc="upper right", bbox_to_anchor=(0.73, 0.88), labelcolor="white")
    return fig

def contour_figure_1by2(
    formation, formation_index, data, fig_param, plot_param=None, individual_cbs=False
):
    """
    A helper function to make a the 2 by 2 contour figures

    Parameters
    ----------
    formation : namedtuple
        tuple with information from the formation needed for the
        plots. dae, a, and domega.

    formation_index : tuple
        the formation index to use

    data : list
        first item is x data, second is y data, third is z data

    fig_param : dict
       Dictionary of kwargs to pass to plt.subplots

    plot_param: dict
       contour key contains a dictionary of parameters passed to contour_plotter as cotour_param and key axes as axes_param

    Returns
    -------
    matplotlib.figure.Figure
        the figure
    """
    if plot_param is None:
        plot_param = {}
        plot_param["contour"] = {
            "cmap": "seismic",
        }
        plot_param["axes"] = {
            "add_title": True,
            "title": None,
            "add_xlabel": None,
            "xlabel": "Incident angle /°",
            "add_ylabel": None,
            "ylabel": "Mean argument of latitude /°",
            "y_major_locator": plt.MultipleLocator(180 / 2),
            "y_minor_locator": plt.MultipleLocator(180 / 2),
        }

    contour_params = plot_param["contour"]
    axes_params = plot_param["axes"]
    colorbar_params = plot_param["colorbar"]
    yaxis_formatter = plot_param["yaxis_formatter"]

    fig, axs = plt.subplots(1, 2, **fig_param)
    xlabel_sequence = (True, True)
    ylabel_sequence = (True, False)

    for i, (ax, (add_xlabel, add_ylabel)) in enumerate(
        zip(axs.flatten(), zip(xlabel_sequence, ylabel_sequence))
    ):
        title = create_plot_title(formation, formation_index[i])
        z = data[2][:, :, formation_index[i]]
        axes_params["title"] = title
        axes_params["add_xlabel"] = add_xlabel
        axes_params["add_ylabel"] = add_ylabel
        if individual_cbs:
            cf = contour_plotter(
                ax,
                (data[0], data[1], z),
                contour_params[i],
                axes_params,
                yaxis_formatter,
            )
            cb = fig.colorbar(cf, ax=ax, **colorbar_params[i])
            cb.set_label(colorbar_params[i]["label"], **plot_param["colorbar_label"])
            cb.ax.tick_params(labelsize="xx-small")
        else:
            cf = contour_plotter(
                ax, (data[0], data[1], z), contour_params, axes_params, yaxis_formatter
            )
    if not individual_cbs:
        fig.subplots_adjust(right=0.8)
        cbar_ax = fig.add_axes([0.85, 0.12, 0.02, 0.75])
        fig.colorbar(cf, cax=cbar_ax, **colorbar_params)
    # fig.colorbar(cf, ax=axs[-1])
    return fig

def contour_figure_different_wind_speed_1by2(
    wind_speeds, wind_index, data, fig_param, plot_param=None, add_latitudes=False, lats=None
):
    """
    A helper function to make a the 2 by 2 contour figures

    Parameters
    ----------
    wind_speeds : ndarray
        the wind speeds for which the data is provided

    wind_index : tuple
        the wind indices to use

    data : list
        first item is x data, second is y data, third is z data

    fig_param : dict
       Dictionary of kwargs to pass to plt.subplots

    plot_param: dict
       contour key contains a dictionary of parameters passed to contour_plotter as cotour_param and key axes as axes_param

    Returns
    -------
    matplotlib.figure.Figure
        the figure
    """
    if plot_param is None:
        plot_param = {}
        plot_param["contour"] = {
            "cmap": "seismic",
        }
        plot_param["axes"] = {
            "add_title": True,
            "title": None,
            "add_xlabel": None,
            "xlabel": "Incidence angle (°)",
            "add_ylabel": None,
            "ylabel": "Mean argument of latitude (°)",
            "y_major_locator": plt.MultipleLocator(180 / 2),
            "y_minor_locator": plt.MultipleLocator(180 / 2),
        }

    contour_params = plot_param["contour"]
    axes_params = plot_param["axes"]
    colorbar_params = plot_param["colorbar"]
    yaxis_formatter = plot_param["yaxis_formatter"]
    latitude_contour_defaults = dict(colors=("w",), linewidths=(0.6,), linestyles=("dashdot",), label="Latitudes")
    latitude_contour_params = plot_param.get("latitude_contour_params", latitude_contour_defaults)

    fig, axs = plt.subplots(1, 2, **fig_param)
    xlabel_sequence = (True, True)
    ylabel_sequence = (True, False)

    for i, (ax, (add_xlabel, add_ylabel)) in enumerate(
        zip(axs.flatten(), zip(xlabel_sequence, ylabel_sequence))
    ):
        title = r"$U =$ " + f"{wind_speeds[wind_index[i]]} m/s"
        z = data[2][:, :, wind_index[i]]
        axes_params["title"] = title
        axes_params["add_xlabel"] = add_xlabel
        axes_params["add_ylabel"] = add_ylabel
        cf = contour_plotter(
            ax, (data[0], data[1], z), contour_params, axes_params, yaxis_formatter
        )
        if add_latitudes:
            CS = ax.contour(
                data[0],
                data[1],
                lats,
                **latitude_contour_params,
            )
            ax.clabel(
                CS,
                fmt="%2.1f",
                fontsize=8,
                rightside_up=True,
                inline=True,
                inline_spacing=15,
            )
    if add_latitudes:
        white_line = mlines.Line2D([], [], color='w', linestyle='dashdot', markersize=15, label=latitude_contour_params["label"])
        fig.legend(handles=(white_line,), frameon=True, facecolor="grey", fontsize="x-small")
    fig.subplots_adjust(right=0.8)
    cbar_ax = fig.add_axes([0.85, 0.12, 0.02, 0.75])
    fig.colorbar(cf, cax=cbar_ax, **colorbar_params)
    return fig
 
def contour_figure_1byn(
    formation,
    formation_index,
    data,
    fig_param,
    plot_param=None,
    add_contour_levels=False,
    add_latitudes=False,
    lats=None
):
    """
    A helper function to make a the 1 by n contour figures

    Parameters
    ----------
    formation : namedtuple
        tuple with information from the formation needed for the
        plots. dae, a, and domega.

    formation_index : tuple
        the formation index to use

    data : list
        first item is x data, second is y data, third is z data

    fig_param : dict
       Dictionary of kwargs to pass to plt.subplots

    plot_param: dict
       contour key contains a dictionary of parameters passed to contour_plotter as cotour_param and key axes as axes_param

    Returns
    -------
    matplotlib.figure.Figure
        the figure
    """
    if plot_param is None:
        plot_param = {}
        plot_param["contour"] = {
            "cmap": "seismic",
        }
        plot_param["axes"] = {
            "add_title": True,
            "title": None,
            "add_xlabel": None,
            "xlabel": "Incidence angle (°)",
            "add_ylabel": None,
            "ylabel": "Mean argument of latitude (°)",
            "y_major_locator": plt.MultipleLocator(180 / 2),
            "y_minor_locator": plt.MultipleLocator(180 / 2),
        }

    contour_params = plot_param["contour"]
    contour_levels = contour_params.pop("contour_labels", None)
    axes_params = plot_param["axes"]
    colorbar_params = plot_param["colorbar"]
    yaxis_formatter = plot_param["yaxis_formatter"]
    latitude_contour_defaults = dict(colors=("w",), linewidths=(0.6,), linestyles=("dashdot",), label="Latitudes")
    latitude_contour_params = plot_param.get("latitude_contour_params", latitude_contour_defaults)

    fig, axs = plt.subplots(1, len(formation_index), **fig_param)
    xlabel_sequence = (True,) * 4
    ylabel_sequence = (True,) + (False,) * 3
    for i, (ax, (add_xlabel, add_ylabel)) in enumerate(
        zip(axs.flatten(), zip(xlabel_sequence, ylabel_sequence))
    ):
        title = create_plot_title(formation, formation_index[i])
        z = data[2][:, :, formation_index[i]]
        axes_params["title"] = title
        axes_params["add_xlabel"] = add_xlabel
        axes_params["add_ylabel"] = add_ylabel
        cf = contour_plotter(
            ax, (data[0], data[1], z), contour_params, axes_params, yaxis_formatter
        )
        if add_contour_levels:
            CS = ax.contour(
                data[0],
                data[1],
                z,
                contour_levels,
                colors=("k",),
                linewidths=(0.6,),
                linestyles=("dashed",),
                label="Height of ambiguity"
            )
            ax.clabel(
                CS,
                fmt="%2.1f",
                fontsize=8,
                rightside_up=True,
                inline=True,
                inline_spacing=15,
            )
        if add_latitudes:
            CS = ax.contour(
                data[0],
                data[1],
                lats,
                **latitude_contour_params,
            )
            ax.clabel(
                CS,
                fmt="%2.1f",
                fontsize=8,
                rightside_up=True,
                inline=True,
                inline_spacing=15,
            )
    legends = []
    if add_contour_levels:
        black_line = mlines.Line2D([], [], color='k', linestyle='dashed', markersize=15, label=colorbar_params["label"])
        legends += [black_line,]
    if add_latitudes:
        white_line = mlines.Line2D([], [], color='w', linestyle='dashdot', markersize=15, label=latitude_contour_params["label"])
        legends += [white_line,]
    if legends:        
        fig.legend(handles=legends, frameon=True, facecolor="grey", fontsize="x-small")
    fig.subplots_adjust(right=0.8)
    cbar_ax = fig.add_axes([0.85, 0.12, 0.02, 0.75])
    fig.colorbar(cf, cax=cbar_ax, **colorbar_params)
    return fig

def contour_figure_1(formation, formation_index, data, fig_param, plot_param=None):
    """
    A helper function to make a the 1 by 6 contour figures

    Parameters
    ----------
    formation : namedtuple
        tuple with information from the formation needed for the
        plots. dae, a, and domega.

    formation_index : int
        the formation index to use

    data : list
        first item is x data, second is y data, third is z data

    fig_param : dict
       Dictionary of kwargs to pass to plt.subplots

    plot_param: dict
       contour key contains a dictionary of parameters passed to contour_plotter as cotour_param and key axes as axes_param

    Returns
    -------
    matplotlib.figure.Figure
        the figure
    """
    if plot_param is None:
        plot_param = {}
        plot_param["contour"] = {
            "cmap": "seismic",
        }
        plot_param["axes"] = {
            "add_title": True,
            "title": None,
            "add_xlabel": None,
            "xlabel": "Incident angle /°",
            "add_ylabel": None,
            "ylabel": "Mean argument of latitude /°",
            "y_major_locator": plt.MultipleLocator(180 / 2),
            "y_minor_locator": plt.MultipleLocator(180 / 2),
        }

    contour_params = plot_param["contour"]
    axes_params = plot_param["axes"]
    colorbar_params = plot_param["colorbar"]
    yaxis_formatter = plot_param["yaxis_formatter"]

    fig, ax = plt.subplots(1, 1, **fig_param)
    add_xlabel = True
    add_ylabel = True

    title = create_plot_title(formation, formation_index)
    z = data[2][:, :, formation_index]
    axes_params["title"] = title
    axes_params["add_xlabel"] = add_xlabel
    axes_params["add_ylabel"] = add_ylabel
    cf = contour_plotter(
        ax, (data[0], data[1], z), contour_params, axes_params, yaxis_formatter
    )
    fig.colorbar(cf, ax=ax, **colorbar_params)
    return fig

def contour_plotter(ax, data, contour_param, axes_param, formatter=None):
    """
    A helper function to make a the contour plots of the uncertainty

    Parameters
    ----------
    ax : Axes
        The axes to draw to

    data : list
       first item is x data, second is y data, third is z data

    conrour_param : dict
       Dictionary of kwargs to pass to ax.contourf

    axes_param : dict
       Dictionary of axes and title parameters

    formatter: plt.FuncFormatter
        y-axis major formatter function (Default value = None)

    Returns
    -------
    out : tuple
        list of artists added
    """
    out = ax.contourf(data[0], data[1], data[2], **contour_param)
    if axes_param["add_title"]:
        ax.set_title(axes_param["title"])
    if axes_param["add_xlabel"]:
        ax.set_xlabel(axes_param["xlabel"])
    if axes_param["add_ylabel"]:
        ax.set_ylabel(axes_param["ylabel"])
        if "y_major_locator" in axes_param:
            ax.yaxis.set_major_locator(axes_param["y_major_locator"])
        if formatter:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(formatter))
        if "y_minor_locator" in axes_param:
            ax.yaxis.set_minor_locator(axes_param["y_minor_locator"])

    return out

def create_plot_title(formation, index, format_dae=".0f", format_domega="03,.0f"):
    """
    A function to create the title for the uncertainty plots based on the index of the formation parameters.

     Parameters
    ----------
    formation : namedtuple
        namedtuple with information from the formation needed for the
        plots. dae, a, and domega.

    index : int
        The time index (days) of the formation parameters to include in the title

    fromat_dae : str
        The dae string format specifier (Default value = ".0f")

    fromat_domega : str
        The domega * a string format specifier (Default value = "03,.0f")

    Returns
    -------
    title : str
        the rendered title
    """
    title = (
        r"$a\Delta e =$ "
        + f"{formation.dae[index]:.0f}"
        + " m, \n"
        + r"$a\Delta\Omega  =$ "
        + f"{np.radians(formation.domega)[index] * formation.a :{format_domega}}"
        + " m"
    )
    return title
