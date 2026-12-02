import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import haversine_distances
from matplotlib.backends.backend_pdf import PdfPages
import os

def plot_elipse(ax, mean, angle, semi_axes, color = 'r'):
    ell = plt.matplotlib.patches.Ellipse(mean, width=2*semi_axes[0], height=2*semi_axes[1], angle=angle, color=color, alpha=0.2)
    ax.add_patch(ell)

def plot_elipse(ax, mean, angle, semi_axes, color = 'r'):
    ell = plt.matplotlib.patches.Ellipse(mean, width=2*semi_axes[0], height=2*semi_axes[1], angle=angle, color=color, alpha=0.2)
    ax.add_patch(ell)





def plot_cluster_view(
    num_cls, clusters,
    data_out_noise, data_in,
    haversine_matrix_cls_all,
    data_4fgl, idx_cls_out_4fgl,
    data_3fhl, idx_cls_out_3fhl,
    data_tevcat, idx_cls_out_tevcat,
    blim=10, llim = 10,
    num_neigh_4fgl = 1, num_neigh_3fhl = 1, num_neigh_tevcat = 1,
    savepath='results/new/',
    **kwargs
):
    fig, ax = plt.subplots(figsize=(8, 8))
    
    l_cls = np.rad2deg(clusters[num_cls].get_coords()[:,1])  % 360 
    l_cls_center = np.rad2deg(clusters[num_cls].get_center()[1]) % 360 
    b_cls = np.rad2deg(clusters[num_cls].get_coords()[:,0])
    b_cls_center = np.rad2deg(clusters[num_cls].get_center()[0])
    K = clusters[num_cls].get_n_counts()
    
    l_data_out_noise = np.rad2deg(data_out_noise[:, 0]) % 360
    b_data_out_noise = np.rad2deg(data_out_noise[:, 1])

    l_data_in = np.rad2deg(data_in[:, 0]) % 360
    b_data_in = np.rad2deg(data_in[:, 1])
    
    # Основные точки
    ax.scatter(l_cls, b_cls, marker='.', color='green', label=rf'$N_{{ph}} = {K}$')
    ax.scatter(l_cls_center, b_cls_center, marker='x', s=100, color='red', label='Cluster center')

    ax.scatter(l_data_out_noise, b_data_out_noise, marker='.', color='black', label='Noise')
    ax.scatter(l_data_in, b_data_in, marker='.', color='black')

    # Расчёт максимального расстояния
    hav_matrix_cls = np.rad2deg(haversine_distances(clusters[num_cls].get_coords(), clusters[num_cls].get_center().reshape(1, -1)))
    r_max = np.max(hav_matrix_cls)
    semi_axes = np.array([r_max / np.cos(np.deg2rad(b_cls_center)), r_max]) #normalization on cos(b)

    # Эллипс
    plot_elipse(ax, np.hstack([[l_cls_center, b_cls_center]]), 0, semi_axes)

    # Настройки графика
    ax.set_aspect(1 / np.cos(np.deg2rad(b_cls_center)))
    ax.set_ylim(b_cls_center - blim/2, b_cls_center + blim/2)
    ax.set_xlim(l_cls_center - llim/2, l_cls_center + llim/2)
    ax.set_xlabel(r'$\ell, \circ$')
    ax.set_ylabel(r'$b, \circ$')
    ax.set_title(f'n_cluster={num_cls}')

    # Поиск ближайших соседей
    ind_near = np.where(haversine_matrix_cls_all[:, num_cls] < 2)[0]
    ind_near = ind_near[ind_near != num_cls]
    for cls in ind_near:#соседние кластеры
        
        l_cls = np.rad2deg(clusters[cls].get_coords()[:,1])
        l_cls_center = np.rad2deg(clusters[cls].get_center()[1])
        b_cls = np.rad2deg(clusters[cls].get_coords()[:,0])
        b_cls_center = np.rad2deg(clusters[cls].get_center()[0])
        
        hav_matrix = np.rad2deg(haversine_distances(clusters[cls].get_coords(), clusters[cls].get_center().reshape(1, -1)))
        r_max = np.max(hav_matrix) 
        semi_axes = np.array([r_max/np.cos(np.deg2rad(b_cls_center)), r_max])
        plot_elipse(ax, np.hstack([[l_cls_center, b_cls_center]]), 0, semi_axes)
        
        ax.scatter(l_cls, b_cls, marker = '.')
        ax.scatter(l_cls_center, b_cls_center, marker = 'x', color = 'red')
        ax.text(l_cls_center , b_cls_center, f'{cls}', fontsize=15, ha='right', va='top', color='green', fontweight = 'bold')

    # Каталог 4FGL
    for j in range(num_neigh_4fgl):
        src = data_4fgl[idx_cls_out_4fgl[num_cls][j]]
        ax.scatter(src['GLON'], src['GLAT'],
                   marker='*', s=400, alpha=0.5, label=src['Source_Name'])

    # Каталог 3FHL
    for j in range(num_neigh_3fhl):
        src = data_3fhl[idx_cls_out_3fhl[num_cls][j]]
        ax.scatter(src['GLON'], src['GLAT'],
                   marker='s', s=100, alpha=0.5, label=src['Source_Name'])

    # Каталог TeVCat
    for j in range(num_neigh_tevcat):
        l_tevcat = data_tevcat['l, deg'].values[int(idx_cls_out_tevcat[num_cls][j])]
        b_tevcat = data_tevcat['b, deg'].values[int(idx_cls_out_tevcat[num_cls][j])]
        ax.scatter(l_tevcat, b_tevcat,
                   marker='d', s=200, alpha=0.5,
                   label=data_tevcat['Name'].values[int(idx_cls_out_tevcat[num_cls][j])])

    ax.grid()
    ax.legend(loc='upper left')
    ax.invert_xaxis()

    # Сохранение результата
    fig.savefig(f'{savepath}{num_cls}.png', dpi=300, bbox_inches='tight')






def plot_all_cls_to_pdf(
    clusters,
    data_out_noise, data_in,
    haversine_matrix_cls_all,
    data_4fgl, idx_cls_out_4fgl,
    data_3fhl, idx_cls_out_3fhl,
    data_tevcat, idx_cls_out_tevcat,
    N, # number os saved cls
    blim=10, llim=10,
    num_neigh_4fgl=1, num_neigh_3fhl=1, num_neigh_tevcat=1,
    savepath='results/new/',
    filename='clusters_all.pdf',
    **kwargs
):
    """Сохраняет N кластеров в один PDF-файл."""
    pdf_path = os.path.join(savepath, filename)
    
    with PdfPages(pdf_path) as pdf:
        for num_cls in range(N):
            fig, ax = plt.subplots(figsize=(8, 8))
            
            # --- Основные данные ---
            l_cls = np.rad2deg(clusters[num_cls].get_coords()[:, 1]) % 360 
            b_cls = np.rad2deg(clusters[num_cls].get_coords()[:, 0])
            l_cls_center = np.rad2deg(clusters[num_cls].get_center()[1]) % 360 
            b_cls_center = np.rad2deg(clusters[num_cls].get_center()[0])
            K = clusters[num_cls].get_n_counts()

            l_data_out_noise = np.rad2deg(data_out_noise[:, 0]) % 360
            b_data_out_noise = np.rad2deg(data_out_noise[:, 1])
            l_data_in = np.rad2deg(data_in[:, 0]) % 360
            b_data_in = np.rad2deg(data_in[:, 1])

            # --- Отрисовка ---
            ax.scatter(l_cls, b_cls, marker='.', color='green', label=rf'$N_{{ph}} = {K}$')
            ax.scatter(l_cls_center, b_cls_center, marker='x', s=100, color='red', label='Cluster center')
            ax.scatter(l_data_out_noise, b_data_out_noise, marker='.', color='black', label='Noise')
            ax.scatter(l_data_in, b_data_in, marker='.', color='black')

            # --- Эллипс ---
            hav_matrix_cls = np.rad2deg(
                haversine_distances(clusters[num_cls].get_coords(),
                                    clusters[num_cls].get_center().reshape(1, -1))
            )
            r_max = np.max(hav_matrix_cls)
            semi_axes = np.array([r_max / np.cos(np.deg2rad(b_cls_center)), r_max])
            plot_elipse(ax, np.hstack([[l_cls_center, b_cls_center]]), 0, semi_axes)

            # --- Настройки ---
            ax.set_aspect(1 / np.cos(np.deg2rad(b_cls_center)))
            ax.set_ylim(b_cls_center - blim / 2, b_cls_center + blim / 2)
            ax.set_xlim(l_cls_center - llim / 2, l_cls_center + llim / 2)
            ax.set_xlabel(r'$\ell, \circ$')
            ax.set_ylabel(r'$b, \circ$')
            ax.set_title(f'Cluster #{num_cls}')
            ax.grid()

            ind_near = np.where(haversine_matrix_cls_all[:, num_cls] < 2)[0]
            ind_near = ind_near[ind_near != num_cls]
            for cls in ind_near:#соседние кластеры
                
                l_cls = np.rad2deg(clusters[cls].get_coords()[:,1])
                l_cls_center = np.rad2deg(clusters[cls].get_center()[1])
                b_cls = np.rad2deg(clusters[cls].get_coords()[:,0])
                b_cls_center = np.rad2deg(clusters[cls].get_center()[0])
                
                hav_matrix = np.rad2deg(haversine_distances(clusters[cls].get_coords(), clusters[cls].get_center().reshape(1, -1)))
                r_max = np.max(hav_matrix) 
                semi_axes = np.array([r_max/np.cos(np.deg2rad(b_cls_center)), r_max])
                plot_elipse(ax, np.hstack([[l_cls_center, b_cls_center]]), 0, semi_axes)
                
                ax.scatter(l_cls, b_cls, marker = '.')
                ax.scatter(l_cls_center, b_cls_center, marker = 'x', color = 'red')
                ax.text(l_cls_center , b_cls_center, f'{cls}', fontsize=15, ha='right', va='top', color='green', fontweight = 'bold')

            # --- Каталоги ---
            for j in range(num_neigh_4fgl):
                src = data_4fgl[idx_cls_out_4fgl[num_cls][j]]
                ax.scatter(src['GLON'], src['GLAT'],
                           marker='*', s=400, alpha=0.5, label=src['Source_Name'])
            
            for j in range(num_neigh_3fhl):
                src = data_3fhl[idx_cls_out_3fhl[num_cls][j]]
                ax.scatter(src['GLON'], src['GLAT'],
                           marker='s', s=100, alpha=0.5, label=src['Source_Name'])
            
            for j in range(num_neigh_tevcat):
                l_tevcat = data_tevcat['l, deg'].values[int(idx_cls_out_tevcat[num_cls][j])]
                b_tevcat = data_tevcat['b, deg'].values[int(idx_cls_out_tevcat[num_cls][j])]
                ax.scatter(l_tevcat, b_tevcat,
                           marker='d', s=200, alpha=0.5,
                           label=data_tevcat['Name'].values[int(idx_cls_out_tevcat[num_cls][j])])

            ax.legend(loc='upper left')

            # --- Добавление страницы в PDF ---
            pdf.savefig(fig)
            plt.close(fig)

















































































































    