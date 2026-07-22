from moabb.datasets import BNCI2014001
dataset = BNCI2014001()
sessions = dataset.get_data()
print("Downloaded successfully.")
print(f"Number of subjects: {len(sessions)}")
print(f"Subject 1 data keys: {list(sessions[1].keys())}")