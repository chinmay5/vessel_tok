dataset_dict = {
        "ATM2022": "atm",
        "AeroPath": "aero",
        "AIIB2023": "aiib",
        "Pulmonary_AV_artery": "pv_artery",
        "Pulmonary_AV_vein": "pv_vein",
        "HiPaS_artery": "hipas_artery",
        "HiPaS_vein": "hipas_vein",
        "PARSE2022": "parse",
        "COSTA": "costa",
    }

def get_expanded_dataset_name(cfg):
        all_datasets = cfg.im_configs.dataset.additional_datasets
        return "_".join(all_datasets)


bad_aero_path_names = {'1', '5', '6', '7', '8', '9', '13', '16', '17', '18', '26'}

bad_aiib_path_names = {'31', '36', '40', '45', '49', '54', '55', '62', '63', '66', '67', '68', '72', '73', '75', '81',
                       '85', '87', '89', '96', '97', '98', '136', '137', '138', '142', '143', '144', '145', '148',
                       '151', '153', '154', '155', '158', '163', '164', '165', '167', '170'}

bad_atm_names = {'007', '012', '013', '053', '067', '080', '085', '099', '121', '131', '140', '148', '160', '163',
                 '167', '177', '179', '186', '187', '189', '193', '194', '198', '202', '203', '220', '254', '255',
                 '277', '361', '501', '503', '505', '641', '646'}
