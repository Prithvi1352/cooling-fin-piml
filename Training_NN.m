%% Training_NN.m  -  Train surrogate NN: (L, H, T_fin) -> Q
%
% NORMALISATION (min-max to [0,1]):
%   Source: Bishop, C.M., "Pattern Recognition and Machine Learning",
%           Springer, 2006, Section 1.1
%
% ARCHITECTURE: Input(3) -> FC(64) -> ReLU -> Drop(0.1)
%                        -> FC(64) -> ReLU -> Drop(0.1)
%                        -> FC(32) -> ReLU
%                        -> FC(1)  -> Regression

Input_Data  = load('Input.csv');   % 3 x N
Output_Data = load('Output.csv');  % 1 x N

%% Min-max normalisation
In_min   = min(Input_Data, [], 2);
In_max   = max(Input_Data, [], 2);
In_range = In_max - In_min;
Input_Norm  = (Input_Data - In_min) ./ In_range;

Out_min   = min(Output_Data);
Out_max   = max(Output_Data);
Out_range = Out_max - Out_min;
Output_Norm = (Output_Data - Out_min) / Out_range;

% Store for use in Optimum_fin_LH.m
norm_params.In_min    = In_min;
norm_params.In_range  = In_range;
norm_params.Out_min   = Out_min;
norm_params.Out_range = Out_range;

%% Train / test split (80/20)
rng(42);
N       = size(Input_Norm, 2);
N_train = round(0.8 * N);
idx     = randperm(N);
tr_idx  = idx(1:N_train);
te_idx  = idx(N_train+1:end);

In_tr  = Input_Norm(:, tr_idx);   Out_tr = Output_Norm(tr_idx);
In_te  = Input_Norm(:, te_idx);   Out_te = Output_Norm(te_idx);

%% Network
layers = [
    featureInputLayer(3, 'Normalization','none', 'Name','input')
    fullyConnectedLayer(64,  'Name','fc1')
    reluLayer('Name','relu1')
    dropoutLayer(0.1, 'Name','drop1')
    fullyConnectedLayer(64,  'Name','fc2')
    reluLayer('Name','relu2')
    dropoutLayer(0.1, 'Name','drop2')
    fullyConnectedLayer(32,  'Name','fc3')
    reluLayer('Name','relu3')
    fullyConnectedLayer(1,   'Name','fc4')
    regressionLayer('Name','output')
];

options = trainingOptions('adam', ...
    'MaxEpochs',           3000, ...
    'InitialLearnRate',    1e-3, ...
    'LearnRateSchedule',   'piecewise', ...
    'LearnRateDropFactor', 0.5, ...
    'LearnRateDropPeriod', 1000, ...
    'ValidationData',      {In_te', Out_te'}, ...
    'ValidationFrequency', 50, ...
    'ValidationPatience',  20, ...
    'Shuffle',             'every-epoch', ...
    'Plots',               'training-progress', ...
    'Verbose',             false);

net = trainNetwork(In_tr', Out_tr', layers, options);

%% Evaluate on test set (physical units)
Out_pred_norm = predict(net, In_te')';
Out_pred      = Out_pred_norm * Out_range + Out_min;
Out_te_phys   = Out_te        * Out_range + Out_min;

mse_val  = mean((Out_te_phys - Out_pred).^2);
rmse_val = sqrt(mse_val);
R2       = 1 - sum((Out_te_phys - Out_pred).^2) / ...
               sum((Out_te_phys - mean(Out_te_phys)).^2);

fprintf('Test RMSE : %.4f W\n', rmse_val);
fprintf('R^2       : %.6f\n',   R2);

%% Scatter plot
In_te_phys = In_te .* In_range + In_min;
figure();
scatter(Out_te_phys, Out_pred, 15, 'filled');
hold on; plot([min(Out_te_phys) max(Out_te_phys)], ...
              [min(Out_te_phys) max(Out_te_phys)], 'r--', 'LineWidth',1.5);
xlabel('FDM Q [W]'); ylabel('NN predicted Q [W]');
title('Parity plot: NN vs FDM on test set');
legend('Test samples','Perfect prediction','Location','northwest');
grid on; axis equal;
