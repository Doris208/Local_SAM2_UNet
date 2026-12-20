# Li et al., Fig. 2. Temperature, grid, retries and photometry are project settings.
teacher_decay = 0.999
diagnostic_threshold = 0.968
target_batch_size = None
buffer_policy = 'copy_student'
srcs = {'t': 0.75, 'r': 0.15, 'temperature': 0.10, 'attempts': 10}
mask_probability = 0.70
grid = 8
jitter_probability = 0.8
factors = [0.75, 1.25]
blur_probability = 0.5
kernel = 5
sigma = [0.15, 1.15]
