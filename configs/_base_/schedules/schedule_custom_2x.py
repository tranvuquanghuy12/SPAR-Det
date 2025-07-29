# training schedule for 1x
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=36, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# learning rate
param_scheduler = [
    dict(
        type='StepLR', step_size = 5, gamma = 0.5
        )
]


optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='Adam', lr=3e-4, weight_decay=0))

lr_config = dict(
    policy= 'step',
    warmup = 'linear', 
    
)

auto_scale_lr = dict(enable=False, base_batch_size=16)
