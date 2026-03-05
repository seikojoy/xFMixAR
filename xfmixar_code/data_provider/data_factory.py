
from data_provider.data_loader_depts import Dataset_Caiso
from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_wind
from torch.utils.data import DataLoader

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'wind': Dataset_wind,
    'caiso': Dataset_Caiso,
}

def data_provider(args, flag, return_full_data=False, shuffle_flag_train=True):

    if args.dataset_name in ['ECL','ETTh1','ETTh2','ETTm1','ETTm2','Exchange','traffic','weather','illness','wind']:

        Data = data_dict[args.data]
        timeenc = 0 if args.embed != 'timeF' else 1

        if flag in ['test', 'val']:
            shuffle_flag = False
            drop_last = True
            batch_size = args.test_batch_size
            freq = args.freq
        else:
            shuffle_flag = shuffle_flag_train
            drop_last = True
            batch_size = args.batch_size
            freq = args.freq

        data_set = Data(
            args, 
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq
        )

        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)

        args.dim_datetime_feats = data_set.dim_datetime_feats

        if return_full_data:
            return data_set, data_set.data_x
        else:
            return data_set, data_loader

    elif args.dataset_name in ['caiso']:

        Data = data_dict[args.data]

        if flag in ['test', 'val']:
            shuffle_flag = False
            drop_last = True
            batch_size = args.test_batch_size
            freq = args.freq
        else:
            shuffle_flag = shuffle_flag_train
            drop_last = True
            batch_size = args.batch_size
            freq = args.freq

        data_set = Data(
            args, 
            root_path=args.root_path,
            flag=flag
        )

        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)

        if return_full_data:
            return data_set, data_set.values
        else:
            return data_set, data_loader
