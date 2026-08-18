import os
import re
import numpy as np
import pandas as pd
import mne
import matplotlib

matplotlib.use('Agg')

# ========== Configuration ==========
data_type = 'HC'  # 'HC' or 'PD'
sample_rate = 500
epoch_len = 2  # seconds
skip_seconds = 10  # seconds to skip at start of emotional conditions

root = r'F:\data'
data_path_upper = os.path.join(root, data_type)
excel_path = os.path.join(root, 'markers.xlsx')
output_base = os.path.join(data_path_upper, 'data')

# Load Excel (no header)
df = pd.read_excel(excel_path, header=None, dtype=str)
df = df.fillna('空值')

# Row indices for PD and HC (fixed)
if data_type == 'PD':
    data_rows = df.values[1:23, :]  # PD rows (2nd to 22nd)
else:
    data_rows = df.values[23:, :]  # HC rows (24th onward)

print(f"Loaded {len(data_rows)} rows (including empty)")

# Find all preprocessed FIF files in the subject directory
all_files = [f for f in os.listdir(data_path_upper) if f.endswith('_preprocessed_rawref.fif')]
print(f"Found {len(all_files)} preprocessed files")

index_records = []

for row in data_rows:
    # 1. Extract participant name
    name_cell = str(row[0])
    if name_cell in ('NONE', 'nan', '') or name_cell.strip() == '':
        continue
    # Remove parenthetical annotations
    person_name_raw = name_cell.split('（')[0].split('(')[0].strip()
    chinese_chars = re.findall('[\u4e00-\u9fff]', person_name_raw)
    if not chinese_chars:
        continue
    person_name = ''.join(chinese_chars)

    # 2. Find matching file
    matched_file = None
    for f in all_files:
        if person_name in f:
            matched_file = f
            break
    if matched_file is None:
        print(f"File not found for {person_name}")
        continue

    # 3. Load data
    raw_path = os.path.join(data_path_upper, matched_file)
    raw = mne.io.read_raw_fif(raw_path, preload=True)
    total_seconds = raw.n_times / sample_rate
    print(f"\n{person_name}: total duration {total_seconds:.1f} s ({raw.n_times} samples)")

    # 4. Read time points (sample indices)
    try:
        ec1_s = float(row[2]) if row[2] != 'NONE' else None
        ec1_e = float(row[3]) if row[3] != 'NONE' else None
        ec2_s = float(row[4]) if row[4] != 'NONE' else None
        ec2_e = float(row[5]) if row[5] != 'NONE' else None
        eo1_s = float(row[6]) if row[6] != 'NONE' else None
        eo1_e = float(row[7]) if row[7] != 'NONE' else None
        eo2_s = float(row[8]) if row[8] != 'NONE' else None
        eo2_e = float(row[9]) if row[9] != 'NONE' else None
        ha_s = float(row[10]) if row[10] != 'NONE' else None
        ha_e = float(row[11]) if row[11] != 'NONE' else None
        sad_s = float(row[12]) if row[12] != 'NONE' else None
        sad_e = float(row[13]) if row[13] != 'NONE' else None
    except ValueError as e:
        print(f"  Data format error: {e}")
        continue


    # 5. Event generator (sample indices -> seconds, with boundary clipping)
    def make_events(start_idx, end_idx, state_label, offset_sec=0):
        if start_idx is None or end_idx is None:
            return []
        start_sec = start_idx / sample_rate + offset_sec
        end_sec = end_idx / sample_rate
        if start_sec >= end_sec:
            return []
        if end_sec > total_seconds:
            print(f"    Truncating {state_label}: end {end_sec:.1f}s -> {total_seconds:.1f}s")
            end_sec = total_seconds
        if start_sec >= end_sec:
            return []
        n_epochs = int((end_sec - start_sec) // epoch_len)
        if n_epochs <= 0:
            return []
        step_samples = int(epoch_len * sample_rate)
        start_sample = int(start_sec * sample_rate)
        starts_sample = np.arange(start_sample, start_sample + n_epochs * step_samples, step_samples)
        max_samples = int(total_seconds * sample_rate)
        starts_sample = starts_sample[starts_sample + step_samples <= max_samples]
        if len(starts_sample) == 0:
            return []
        return [(int(s), state_label) for s in starts_sample]


    # 6. Generate events (skip first 10 seconds for emotional conditions)
    events = []
    events.extend(make_events(ec1_s, ec1_e, 0, 0))
    events.extend(make_events(ec2_s, ec2_e, 0, 0))
    events.extend(make_events(eo1_s, eo1_e, 1, 0))
    events.extend(make_events(eo2_s, eo2_e, 1, 0))
    events.extend(make_events(ha_s, ha_e, 2, skip_seconds))
    events.extend(make_events(sad_s, sad_e, 3, skip_seconds))

    if not events:
        print(f"  No valid events for {person_name}")
        continue

    events.sort(key=lambda x: x[0])
    events_array = np.array([(t, 0, label) for t, label in events], dtype=int)
    print(f"  Generated {len(events)} event segments")

    # 7. Create Epochs with automatic rejection
    reject_criteria = dict(eeg=300e-6)  # 300 µV
    flat_criteria = dict(eeg=1e-6)  # 1 µV
    epochs_all = mne.Epochs(
        raw,
        events_array,
        event_id={'EC': 0, 'EO': 1, 'Happy': 2, 'Sad': 3},
        tmin=0, tmax=epoch_len,
        baseline=None,
        preload=True,
        reject=reject_criteria,
        flat=flat_criteria,
        reject_by_annotation=True
    )

    print(f"  Retained {len(epochs_all)} epochs after rejection")

    # Save drop log
    os.makedirs(output_base, exist_ok=True)
    log_path = os.path.join(output_base, f'{person_name}_drop_log.txt')
    with open(log_path, 'w') as f:
        f.write(f"Subject: {person_name}\n")
        f.write(f"Total events: {len(events)}, Rejected: {len(epochs_all.drop_log)}\n")
        f.write("Drop reasons:\n")
        for i, log_entry in enumerate(epochs_all.drop_log):
            f.write(f"  {i}: {log_entry}\n")

    # 8. Save four state files separately
    subdirs = {'EC': '闭眼', 'EO': '睁眼', 'Happy': '快乐', 'Sad': '悲伤'}
    state_paths = {}
    for state, sub in subdirs.items():
        dir_path = os.path.join(output_base, sub)
        os.makedirs(dir_path, exist_ok=True)
        state_paths[state] = os.path.join(dir_path, f'{person_name}-epo.fif')

    epochs_ec = epochs_all['EC']
    epochs_eo = epochs_all['EO']
    epochs_happy = epochs_all['Happy']
    epochs_sad = epochs_all['Sad']

    if len(epochs_ec) > 0:
        epochs_ec.save(state_paths['EC'], overwrite=True)
    if len(epochs_eo) > 0:
        epochs_eo.save(state_paths['EO'], overwrite=True)
    if len(epochs_happy) > 0:
        epochs_happy.save(state_paths['Happy'], overwrite=True)
    if len(epochs_sad) > 0:
        epochs_sad.save(state_paths['Sad'], overwrite=True)

