def simulate_multiplex_edit(
    dog_row,
    edit_dict,
    working_weights,
    longevity_weights,
    work_mean,
    work_std,
    long_mean,
    long_std,
):
  # 1. Copy the dog's row (you already wrote this!)
  edited_row = dog_row.copy()

  # 2. Loop over edit_dict and overwrite each target SNP on edited_row  <-- FOCUS HERE ONLY
  for snp, value in edit_dict.items():
    edited_row[snp] = value

  # 3. Recalculate raw PGS for both traits
  new_raw_work = edited_row[working_weights["SNP"]].astype(float).values @ working_weights["BETA_WORKING"].values
  new_raw_long = edited_row[longevity_weights["SNP"]].astype(float).values @ longevity_weights["BETA_LONGEVITY"].values

  # 4. Standardize into z-scores using the original 50-dog mean and std
  new_z_work = (new_raw_work - work_mean) / work_std
  new_z_long = (new_raw_long - long_mean) / long_std

  # 5. Return before and after (z_working, z_longevity) pairs
  before = (dog_row["Z_WORKING"], dog_row["Z_LONGEVITY"])
  after = (new_z_work, new_z_long)
  return before, after

def filter_snps(weights_df, p_col, threshold=0.05):
  return weights_df[weights_df[p_col] < threshold]

def compute_pgs(dogs_df, filtered_weights, beta_col):
  raw_pgs = dogs_df[filtered_weights["SNP"]].astype(float).values @ filtered_weights[beta_col].values
  z_score = (raw_pgs - raw_pgs.mean()) / raw_pgs.std()
  return raw_pgs, z_score

def rank_candidates(dogs_df, z_longevity, z_working):
  copy_df = dogs_df.copy()
  candidates = []
  for idx, row in copy_df.iterrows():
    is_beaten = (((copy_df[z_working] >= row[z_working]) & (copy_df[z_longevity] > row[z_longevity])) | ((copy_df[z_working] > row[z_working]) & (copy_df[z_longevity] >= row[z_longevity]))).any()
    candidates.append(not is_beaten)
  copy_df["IS_PARETO"] = candidates
  return copy_df

