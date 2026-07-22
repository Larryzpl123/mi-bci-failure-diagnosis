# Look at one subject's data
subject_1 = sessions[1]
print(f"Subject 1 sessions: {list(subject_1.keys())}")

# Get first session
first_session_key = list(subject_1.keys())[0]
first_session = subject_1[first_session_key]
print(f"Runs in session: {list(first_session.keys())}")

# Get one run — it's an MNE Raw object
first_run_key = list(first_session.keys())[0]
raw = first_session[first_session_key][first_run_key] if isinstance(first_session[first_session_key], dict) else first_session[first_run_key]
print(f"Sampling rate: {raw.info['sfreq']} Hz")
print(f"Channels: {len(raw.ch_names)}")
print(f"Duration: {raw.times[-1]:.1f} seconds")
print(f"Channel names: {raw.ch_names[:5]}...")  # first 5