from nilearn.image import mean_img
import matplotlib.pyplot as plt
import os
# Example: Average all your generated maps into one "meta" mass-map
all_maps = [os.path.join('/home/lseak/Projects/psycLLM/maps_full_test', f) for f in os.listdir('/home/lseak/Projects/psycLLM/maps_full_test') if f.endswith('.nii.gz')]
average_map = mean_img(all_maps)

# Save the aggregated map
average_map.to_filename("./combined_all_map_wo_Degenerative.nii.gz")

