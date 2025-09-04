import os.path

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path



root = Path(__file__)
for i in range(3):
	root = root.parent


def _read_wav_csv(csv_path: str):
	r"""
	Read wav

	Args:
		csv_path:

	Returns: t_list, v_list; unit: us, V

	"""
	with open(csv_path, "r") as csv_f:
		content = csv_f.readlines()

	t_list, v_list = [], []
	data_start = False
	for line in content:
		if data_start and len(line.strip()) > 0:
			tt, vv = tuple(line.strip().split(","))
			t_list.append(float(tt) * 1e6)
			v_list.append(float(vv))

		if not data_start and len(line.strip()) > 0 and line.strip().split(",")[0] == "TIME":
			data_start = True
	return t_list, v_list


def read_aimc_wave_data():
	t_begin = 1e-1
	aimc_wave_dir = root / r"experiment/latency/oscilloscope-data/aimc"
	image_dir = root / r"images/latency"
	if not os.path.exists(str(image_dir)):
		os.makedirs(str(image_dir))
	image_path = str(image_dir / r"aimc_latency.svg")

	ch1_path = aimc_wave_dir / r"ch1.csv"
	ch2_path = aimc_wave_dir / r"ch2.csv"

	ch1_t, ch1_v = _read_wav_csv(str(ch1_path))
	ch2_t, ch2_v = _read_wav_csv(str(ch2_path))

	ch2_t_clip = [t for t in ch2_t if t_begin <= t <= 3e3]
	ch2_v_clip = [ch2_v[idx] for idx in range(len(ch2_t)) if t_begin <= ch2_t[idx] <= 3e3]

	v_max, v_min = max(ch2_v_clip), min(ch2_v_clip)
	ch2_v_clip = (np.array(ch2_v_clip) - v_min) / (v_max - v_min)

	fig, ax = plt.subplots(1, 1, figsize=(6, 6))
	ax.plot(ch2_t_clip, ch2_v_clip)
	ax.set_xlim(t_begin, 3e3)
	ax.semilogx()
	ax.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="x", which='minor', length=2, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="y", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="y", which='minor', length=2, width=0.5, colors='black', direction='in')

	plt.savefig(image_path)


def read_digital_wave_data():
	digital_wave_dir = root / r"experiment/latency/oscilloscope-data/digital"
	t_begin = 1e-1

	image_dir = root / r"images/latency"
	if not os.path.exists(str(image_dir)):
		os.makedirs(str(image_dir))
	image_path = str(image_dir / r"digital_latency.svg")
	zoom_in_path = str(image_dir / r"digital_latency_zoom_in.svg")

	mat_start_path = digital_wave_dir / r"Tek000.csv"
	mat_complete_path = digital_wave_dir / r"Tek001.csv"

	adc_mat_start_path = digital_wave_dir / r"Tek002.csv"
	adc_mat_complete_path = digital_wave_dir / r"Tek003.csv"

	adc_mat_dac_start_path = digital_wave_dir / r"Tek004.csv"
	adc_mat_dac_complete_path = digital_wave_dir / r"Tek005.csv"

	mat_start_t, mat_start_v = _read_wav_csv(csv_path=mat_start_path)
	mat_complete_t, mat_complete_v = _read_wav_csv(csv_path=mat_complete_path)

	adc_mat_start_t, adc_mat_start_v = _read_wav_csv(csv_path=adc_mat_start_path)
	adc_mat_complete_t, adc_mat_complete_v = _read_wav_csv(csv_path=adc_mat_complete_path)

	adc_mat_dac_start_t, adc_mat_dac_start_v = _read_wav_csv(csv_path=adc_mat_dac_start_path)
	adc_mat_dac_complete_t, adc_mat_dac_complete_v = _read_wav_csv(csv_path=adc_mat_dac_complete_path)

	adc_mat_end_time = 0
	for idx, adc_pulse_v in enumerate(adc_mat_complete_v):
		if adc_pulse_v > 0.5:
			adc_mat_end_time = adc_mat_complete_t[idx]
			break

	mat_end_time = 0
	for idx, pulse_v in enumerate(mat_complete_v):
		if pulse_v > 0.5:
			mat_end_time = mat_complete_t[idx]
			break

	adc_end_time = adc_mat_end_time - mat_end_time
	mat_start_t = np.array(mat_start_t) + adc_end_time

	mat_v_max, mat_v_min = max(mat_start_v), min(mat_start_v)
	mat_start_v = (np.array(mat_start_v) - mat_v_min) / (mat_v_max - mat_v_min)

	t_lim = mat_start_t[-1]
	print(t_lim)

	adc_mat_t_clip = [t_data for t_data in adc_mat_complete_t if t_begin <= t_data <= t_lim]
	adc_mat_v_clip = [adc_mat_complete_v[idx] for idx in range(len(adc_mat_complete_t)) if t_begin <= adc_mat_complete_t[idx] <= t_lim]

	adc_mat_v_max, adc_mat_v_min = max(adc_mat_v_clip), min(adc_mat_v_clip)
	print(adc_mat_v_max, adc_mat_v_min)
	adc_mat_v_clip = (np.array(adc_mat_v_clip) - adc_mat_v_min) / (adc_mat_v_max - adc_mat_v_min)

	print("mat end: ", mat_end_time)
	print("adc mat end: ", adc_mat_end_time)

	fig1, ax1 = plt.subplots(1, 1, figsize=(6, 6))
	ax1.plot(mat_start_t, mat_start_v)
	ax1.plot(adc_mat_t_clip, adc_mat_v_clip)
	ax1.semilogx()
	ax1.set_xlim(t_begin, 3e3)
	ax1.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	ax1.tick_params(axis="x", which='minor', length=2, width=0.5, colors='black', direction='in')
	ax1.tick_params(axis="y", which='major', length=3, width=0.5, colors='black', direction='in')
	ax1.tick_params(axis="y", which='minor', length=2, width=0.5, colors='black', direction='in')
	plt.savefig(image_path)

	fig2, ax2 = plt.subplots(1, 1, figsize=(6, 6))
	ax2.plot(mat_start_t, mat_start_v)
	ax2.plot(adc_mat_t_clip, adc_mat_v_clip)
	ax2.semilogx()
	ax2.set_xlim(0.972e3, 0.997e3)
	zoom_in_xticks = np.arange(9.75e3, 0.997e3, 0.05e3)
	ax2.set_xticks(zoom_in_xticks)
	ax2.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	ax2.tick_params(axis="x", which='minor', length=2, width=0.5, colors='black', direction='in')
	ax2.tick_params(axis="y", which='major', length=3, width=0.5, colors='black', direction='in')
	ax2.tick_params(axis="y", which='minor', length=2, width=0.5, colors='black', direction='in')
	plt.savefig(zoom_in_path)


read_aimc_wave_data()
read_digital_wave_data()





