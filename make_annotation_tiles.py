# this script is for testing new codes intended for a cleaner pipeline and preprocessing steps
# a master Excel sheet (xlsx) will be needed in order to provide ir dmt file direction ,annotation direction and patient
# metadata. Tools are based on Dr Dougal Ferguson's PyIR toolkit.

import sys

sys.path.append(r"C:\Users\y78626yw\PycharmProjects\pythonProject2\misc_tools_19_2_2025-main")
sys.path.append(r"C:\Users\y78626yw\PycharmProjects\pythonProject2\PyIR-main\src")
import os
import numpy as np
import matplotlib
import cv2

matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from importlib import reload

import time
import csv
import pandas as pd
from matplotlib.widgets import Slider
import pickle
import smartimage
import spectra_prep
import dataloader
from pyir_spectralcollection import PyIR_SpectralCollection
from sklearn.cluster import KMeans


master_xlsx_path = "C:\\master_excel_sheet\\ML.xlsx"
# load master Excel sheet
dl = dataloader.Dataloader(master_xlsx_path)
dl.load_file_directory()

image_root_folder_path = r"C:\Users\y78626yw\PycharmProjects\pythonProject2\annotation"

grouped_df, cols, keys = dl.groupby_data()  # should be grouped by patient, then generate a larger tile contains all cores from that patient
grouped_df = grouped_df.fillna(0)
ir_arr = grouped_df['FTIR_file'].values.astype(str)

tissue_section_arr = grouped_df['tissue_section'].values
patient_ir_arr = grouped_df['patient_ID.'].values

func_dict = {
 # 'airpls_correction': {'visual':False},
 'point_min2zero': {},
 'band_cropping': {'visual': False},
 'normalisation': {'visual': False},
 'wt_denoising': {'level': 3, 'visual': False},
 'sg_deriv': {'visual': False},
 'band_removing': {'ranges': [1345, 1495], 'visual': True}}

for i in range(len(ir_arr)):
    if len(ir_arr[i]) <= 5:
        continue

    patient_id = patient_ir_arr[i]
    # if tissue_section_arr[i] == 'a':
    #     img_name = patient_ir_arr[i] + '_' + core_location_arr[i]
    # else:
    #     img_name = patient_ir_arr[i] + '_' + core_location_arr[i] + '_' + g_status_arr[i]

    img_name = patient_ir_arr[i] + '_' + tissue_section_arr[i]

    full_path_grey = os.path.join(image_root_folder_path, patient_id, img_name + '.png')
    # full_path_kmeans = os.path.join(image_root_folder_path, patient_id, img_name + '_kmeans.png')
    check_lst = os.listdir(os.path.join((image_root_folder_path+ "\\" + patient_id)))

    if full_path_grey.split('\\')[-1]  in check_lst:
        _ = full_path_grey.split('\\')[-1]
        print(f"{_} and {__} exist, skip")
        continue
    tile = dl.load_pyir_data(ir_arr[i])
    si = smartimage.SmartImage(tile)

    area_data = tile.area_between(1600, 1700, tile.data, tile.wavenumbers)
    area_data[area_data >= 15] = np.mean(area_data)

    _ = 1.5
    while True:
        tissue_mask = dl.create_mask(threshold=_)
        a = input('Good with this mask? (y/n): ')
        if a == 'y':
            dl.tissue_mask_lst.append(tissue_mask)
            break
        elif a == 'n':
            _ = float(input('New threshold: '))
        else:
            print('Invalid input')
    pl = spectra_prep.PrepLine(dl.data, dl.wavn, dl.xpx, dl.ypx, tissue_mask)
    pl.apply_mask()


    pl.customised_pipeline(pipeline_dict=func_dict)
    # kmeans = KMeans(n_clusters=4)
    # kmeans.fit(pl.data)
    # k_labels = kmeans.labels_ + 1
    # k_img = pl.rebuild_img_data(k_labels, pl.xpx, pl.ypx, tissue_mask)

    si.export2img(area_data, full_path_grey)
    # si.export2img(k_img, full_path_kmeans, if_grey=False, colormap=cv2.COLORMAP_VIRIDIS)
