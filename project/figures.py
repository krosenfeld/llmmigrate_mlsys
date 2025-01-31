import os
from matplotlib import font_manager
import matplotlib.pyplot as plt
import project

__all__ = ['init_figure']

def init_figure(font='rosario', dpi=200):
    print("init figure")
    font_dirs = [project.paths.figures / 'rosario']
    for dir in font_dirs:
        assert os.path.exists(dir), f"Font directory {dir} does not exist"
    font_files = font_manager.findSystemFonts(fontpaths=font_dirs)

    for font_file in font_files:
        font_manager.fontManager.addfont(font_file)

    # set font
    plt.rcParams['font.family'] = 'Rosario'
    plt.rcParams['figure.dpi'] = dpi