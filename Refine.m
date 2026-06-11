%% Refine.m  -  Stage 2: Adaptive refinement of surrogate in promising region
%
% CONCEPT: Surrogate-assisted optimisation with adaptive refinement.
%
%   The global NN (Stage 1) identified the promising region of the design
%   space but had ~50% error there because the global training data was too
%   coarse (20 pts/dimension over a large domain). This script:
%
%   1. Generates a dense FDM dataset of 10x10x10 = 1000 points targeted
%      specifically at the promising region identified by Stage 1.
%
%   2. Trains a LOCAL surrogate NN on this refined data. Because the local
%      NN only needs to learn the physics over a small subregion, it can
%      achieve much higher accuracy with far fewer training points than
%      the global NN.
%
%   3. Re-runs the optimisation using the local surrogate.
%
% This is the standard workflow in aerospace MDO (multidisciplinary design
% optimisation). The global surrogate guides where to spend the expensive
% simulation budget; the local surrogate provides the accuracy needed for
% a reliable optimum.
%
% REFERENCE:
%   Forrester, A.I.J., Sobester, A., Keane, A.J.,
%   "Engineering Design via Surrogate Modelling: A Practical Guide",
%   Wiley, 2008, Chapter 5 (infill and adaptive sampling strategies)
%
% PROMISING REGION (identified from Stage 1 global NN result):
%   L in [0.05, 0.50] m
%   H in [0.05, 0.30] m
%   T in [0.006, 0.025] m
%
% These bounds are set wider than the Stage 1 optimum to ensure the true
% optimum is not cut off by the refinement region boundaries.

fprintf('\n=== Stage 2: Adaptive Refinement ===\n');

%% Refined region bounds
% Bounds centred on global optimum (L=0.24, H=0.08, T=0.006)
% T lower bound extended below 0.006 to allow optimiser to move freely
% H upper bound widened to give interior room above global optimum
L_ref_min = 0.05;   L_ref_max = 0.60;
H_ref_min = 0.05;   H_ref_max = 0.40;
T_ref_min = 0.006;  T_ref_max = 0.035;

No_ref = 10;   % 10x10x10 = 1000 points

L_ref = linspace(L_ref_min, L_ref_max, No_ref);
H_ref = linspace(H_ref_min, H_ref_max, No_ref);
T_ref = linspace(T_ref_min, T_ref_max, No_ref);

[LL_r, HH_r, TT_r] = ndgrid(L_ref, H_ref, T_ref);
Input_Ref = [LL_r(:), HH_r(:), TT_r(:)]';   % 3 x 1000

N_ref = size(Input_Ref, 2);
Q_ref = zeros(1, N_ref);

% Set regenerate_data = false to skip FDM calls and load existing CSVs.
% Set to true only when refinement bounds change significantly.
regenerate_refined = false;

if regenerate_refined
    fprintf('Generating %d refined FDM samples in promising region...\n', N_ref);
    for i = 1:N_ref
        Q_ref(i) = fin_heat_FDM(Input_Ref(1,i), Input_Ref(2,i), Input_Ref(3,i), 0);
        if mod(i, 100) == 0
            fprintf('  Refined data: %d / %d complete\n', i, N_ref);
        end
    end
    writematrix(Input_Ref, 'Input_Refined.csv');
    writematrix(Q_ref,     'Output_Refined.csv');
    fprintf('Refined data saved.\n');
else
    fprintf('Loading existing refined data...\n');
    Input_Ref = load('Input_Refined.csv');
    Q_ref     = load('Output_Refined.csv');
    fprintf('Loaded %d samples.\n', length(Q_ref));
end

%% Train local surrogate NN on refined data
fprintf('\nTraining local surrogate NN on refined data...\n');

%% Normalisation
In_ref_min   = min(Input_Ref, [], 2);
In_ref_max   = max(Input_Ref, [], 2);
In_ref_range = In_ref_max - In_ref_min;
Input_Ref_Norm  = (Input_Ref - In_ref_min) ./ In_ref_range;

Out_ref_min   = min(Q_ref);
Out_ref_max   = max(Q_ref);
Out_ref_range = Out_ref_max - Out_ref_min;
Output_Ref_Norm = (Q_ref - Out_ref_min) / Out_ref_range;

% Store local normalisation parameters separately
norm_params_local.In_min    = In_ref_min;
norm_params_local.In_range  = In_ref_range;
norm_params_local.Out_min   = Out_ref_min;
norm_params_local.Out_range = Out_ref_range;

%% Train/test split
rng(42);
N_loc     = size(Input_Ref_Norm, 2);
N_tr_loc  = round(0.8 * N_loc);
idx_loc   = randperm(N_loc);
tr_loc    = idx_loc(1:N_tr_loc);
te_loc    = idx_loc(N_tr_loc+1:end);

In_tr_loc  = Input_Ref_Norm(:, tr_loc);
Out_tr_loc = Output_Ref_Norm(tr_loc);
In_te_loc  = Input_Ref_Norm(:, te_loc);
Out_te_loc = Output_Ref_Norm(te_loc);

%% Local network — smaller than global since region is smaller
% Fewer neurons needed: the local Q(L,H,T) surface is smoother and
% simpler than the global surface spanning the full design space.
layers_local = [
    featureInputLayer(3,  'Normalization','none', 'Name','input')
    fullyConnectedLayer(32, 'Name','fc1')
    reluLayer('Name','relu1')
    fullyConnectedLayer(32, 'Name','fc2')
    reluLayer('Name','relu2')
    fullyConnectedLayer(16, 'Name','fc3')
    reluLayer('Name','relu3')
    fullyConnectedLayer(1,  'Name','fc4')
    regressionLayer('Name','output')
];

options_local = trainingOptions('adam', ...
    'MaxEpochs',           5000, ...
    'InitialLearnRate',    1e-3, ...
    'LearnRateSchedule',   'piecewise', ...
    'LearnRateDropFactor', 0.5, ...
    'LearnRateDropPeriod', 1500, ...
    'ValidationData',      {In_te_loc', Out_te_loc'}, ...
    'ValidationFrequency', 50, ...
    'ValidationPatience',  30, ...
    'Shuffle',             'every-epoch', ...
    'Plots',               'training-progress', ...
    'Verbose',             false);

net_local = trainNetwork(In_tr_loc', Out_tr_loc', layers_local, options_local);

%% Evaluate local NN on test set
Out_pred_loc_norm = predict(net_local, In_te_loc')';
Out_pred_loc      = Out_pred_loc_norm * Out_ref_range + Out_ref_min;
Out_te_loc_phys   = Out_te_loc       * Out_ref_range + Out_ref_min;

rmse_local = sqrt(mean((Out_te_loc_phys - Out_pred_loc).^2));
R2_local   = 1 - sum((Out_te_loc_phys - Out_pred_loc).^2) / ...
                 sum((Out_te_loc_phys - mean(Out_te_loc_phys)).^2);

fprintf('Local NN — Test RMSE : %.4f W\n', rmse_local);
fprintf('Local NN — R^2       : %.6f\n',   R2_local);

%% Parity plot for local NN
In_te_loc_phys = In_te_loc .* In_ref_range + In_ref_min;
figure();
scatter(Out_te_loc_phys, Out_pred_loc, 20, 'filled');
hold on;
plot([min(Out_te_loc_phys) max(Out_te_loc_phys)], ...
     [min(Out_te_loc_phys) max(Out_te_loc_phys)], 'r--', 'LineWidth', 1.5);
xlabel('FDM Q [W]'); ylabel('Local NN Q [W]');
title('Local surrogate parity plot (refined region)');
legend('Test samples','Perfect prediction','Location','northwest');
grid on; axis equal;

%% Re-run optimisation using local surrogate
fprintf('\n=== Stage 3: Re-optimisation with local surrogate ===\n');

rho_fin     = 2800;    % Al 2014-T6 density [kg/m^3] -- ASM Al 2014-T6 datasheet
M_budget    = 500.0;   % match global search [kg]
eta_min     = 0.50;
epsilon_min = 2.0;
gap_fin     = 0.005;

%% Dense search grid within refined region
NoP_loc = 50;   % finer grid since region is smaller
L_loc = linspace(L_ref_min, L_ref_max, NoP_loc);
H_loc = linspace(H_ref_min, H_ref_max, NoP_loc);
T_loc = linspace(T_ref_min, T_ref_max, NoP_loc);
% Note: refinement region set around global optimum (L~0.78, H~0.05, T~0.006)
% with wider bounds to ensure true interior optimum is captured

[LL_l, HH_l, TT_l] = ndgrid(L_loc, H_loc, T_loc);
LHT_loc = [LL_l(:), HH_l(:), TT_l(:)]';

%% Predict with local NN
LHT_loc_norm = (LHT_loc - norm_params_local.In_min) ./ norm_params_local.In_range;
Q_loc_norm   = predict(net_local, LHT_loc_norm')';
Q_loc        = Q_loc_norm * Out_ref_range + Out_ref_min;

N_loc_pts = size(LHT_loc, 2);

obj_loc  = -inf(N_loc_pts, 1);
eta_loc  =  zeros(N_loc_pts, 1);
eps_loc  =  zeros(N_loc_pts, 1);
feas_loc =  false(N_loc_pts, 1);

for i = 1:N_loc_pts
    L_i = LHT_loc(1,i);
    H_i = LHT_loc(2,i);
    T_i = LHT_loc(3,i);
    Q_i = Q_loc(i);

    num_fins_i = floor(pi * inner_dia / (T_i + gap_fin));
    if num_fins_i < 1, continue; end

    M_array_i = num_fins_i * rho_fin * L_i * H_i * T_i;
    Q_array_i = num_fins_i * Q_i;

    eta_i = Efficiency(T_inf, T_o, L_i, H_i, T_i, Q_i);

    Ac_i     = L_i * T_i;
    p_i      = 2 * (L_i + T_i);
    H_corr_i = H_i + Ac_i / p_i;
    A_fin_i  = 2*L_i*H_corr_i + 2*H_corr_i*T_i + L_i*T_i;
    eps_i    = (A_fin_i / Ac_i) * eta_i;

    eta_loc(i) = eta_i;
    eps_loc(i) = eps_i;

    if M_array_i <= M_budget && eta_i >= eta_min && eps_i >= epsilon_min
        obj_loc(i)  = Q_array_i;
        feas_loc(i) = true;
    end
end

feas_idx = find(feas_loc);
if isempty(feas_idx)
    % Diagnostic: find out which constraint is killing all points
    n_mass = sum(cellfun(@(i) rho_fin * floor(pi*inner_dia/(LHT_loc(3,i)+gap_fin)) * ...
        LHT_loc(1,i)*LHT_loc(2,i)*LHT_loc(3,i) <= M_budget, num2cell(1:N_loc_pts)));
    n_eta  = sum(eta_loc >= eta_min);
    n_eps  = sum(eps_loc >= epsilon_min);
    n_all  = sum(eta_loc >= eta_min & eps_loc >= epsilon_min);
    fprintf('DIAGNOSTIC — points passing each constraint:\n');
    fprintf('  Mass budget (M<=%.0fkg) : %d / %d\n', M_budget, n_mass, N_loc_pts);
    fprintf('  Efficiency  (eta>=%.2f) : %d / %d\n', eta_min,  n_eta,  N_loc_pts);
    fprintf('  Effectiveness (eps>=%.1f): %d / %d\n', epsilon_min, n_eps, N_loc_pts);
    fprintf('  Eta AND Eps together    : %d / %d\n', n_all, N_loc_pts);
    fprintf('  eta range: [%.3f, %.3f]\n', min(eta_loc), max(eta_loc));
    fprintf('  eps range: [%.3f, %.3f]\n', min(eps_loc), max(eps_loc));
    error('No feasible geometry in refined region. See diagnostic above.');
end

[~, best_loc] = max(obj_loc(feas_idx));
best_loc_idx  = feas_idx(best_loc);

L_opt   = LHT_loc(1, best_loc_idx);
H_opt   = LHT_loc(2, best_loc_idx);
T_opt   = LHT_loc(3, best_loc_idx);
Q_opt   = Q_loc(best_loc_idx);
eta_opt = eta_loc(best_loc_idx);
eps_opt = eps_loc(best_loc_idx);
max_eff = eta_opt;

num_fins  = floor(pi * inner_dia / (T_opt + gap_fin));
mass_opt  = rho_fin * L_opt * H_opt * T_opt;
M_array   = num_fins * mass_opt;

fprintf('\nOptimum (local surrogate, M_array <= %.0f kg):\n', M_budget);
fprintf('  L_opt      = %.4f m\n',  L_opt);
fprintf('  H_opt      = %.4f m\n',  H_opt);
fprintf('  T_opt      = %.4f m\n',  T_opt);
fprintf('  Q_opt (NN) = %.2f W\n',  Q_opt);
fprintf('  eta_f      = %.2f %%\n', eta_opt*100);
fprintf('  epsilon_f  = %.4f\n',    eps_opt);
fprintf('  num_fins   = %d\n',      num_fins);
fprintf('  M_array    = %.2f kg\n', M_array);

%% Verify with FDM
fprintf('\nVerifying with FDM solver...\n');
[Q_fdm, ~, ~, ~] = fin_heat_FDM(L_opt, H_opt, T_opt, 1);
fprintf('  Q_opt (FDM) = %.2f W\n', Q_fdm);
fprintf('  NN error    = %.2f %%\n', abs(Q_opt - Q_fdm)/Q_fdm * 100);

%% Final array performance
Q_array   = num_fins * Q_fdm;
surf_area = pi * inner_dia * L_opt;
Ac_opt    = L_opt * T_opt;
p_opt     = 2 * (L_opt + T_opt);

[fin_effectiveness, overall_effectiveness] = Effectiveness( ...
    eta_opt, L_opt, H_opt, T_opt, Ac_opt, p_opt, surf_area, num_fins);

fprintf('\nFinal array performance (%d fins):\n',  num_fins);
fprintf('  Q_array             = %.2f W\n',        Q_array);
fprintf('  M_array             = %.2f kg\n',       M_array);
fprintf('  Q_array/M_array     = %.2f W/kg\n',     Q_array/M_array);
fprintf('  Fin effectiveness   = %.4f\n',          fin_effectiveness);
fprintf('  Overall array eff.  = %.4f\n',          overall_effectiveness);

%% Boundary check
tol_bnd = 1e-6;
on_boundary = ...
    abs(L_opt - L_ref_min) < tol_bnd || abs(L_opt - L_ref_max) < tol_bnd || ...
    abs(H_opt - H_ref_min) < tol_bnd || abs(H_opt - H_ref_max) < tol_bnd || ...
    abs(T_opt - T_ref_min) < tol_bnd || abs(T_opt - T_ref_max) < tol_bnd;

if on_boundary
    warning('Optimum is on refinement region boundary. Consider widening refinement bounds.');
else
    fprintf('\nOptimum is interior to refined region — reliable result.\n');
end

%% Plot: Q_array surface in refined region at T = T_opt
Q_loc_cube   = reshape(Q_loc,     [NoP_loc, NoP_loc, NoP_loc]);
eta_loc_cube = reshape(eta_loc,   [NoP_loc, NoP_loc, NoP_loc]);
feas_cube    = reshape(feas_loc,  [NoP_loc, NoP_loc, NoP_loc]);
[~, T_loc_idx] = min(abs(T_loc - T_opt));

num_fins_2D = floor(pi * inner_dia ./ (TT_l(:,:,T_loc_idx) + gap_fin));
Q_arr_2D    = num_fins_2D .* Q_loc_cube(:,:,T_loc_idx);
Q_arr_2D(~feas_cube(:,:,T_loc_idx)) = NaN;

figure();
surf(L_loc, H_loc, Q_arr_2D', 'EdgeColor','none');
shading interp; colorbar;
hold on;
plot3(L_opt, H_opt, num_fins*Q_opt, 'ro', 'MarkerSize',14, ...
      'MarkerFaceColor','r', 'DisplayName','Optimum');
title(sprintf('Q_{array} [W] — refined region, T_{fin}=%.3fm, M\\leq%.0fkg', ...
    T_loc(T_loc_idx), M_budget));
xlabel('Length L [m]'); ylabel('Height H [m]'); zlabel('Q_{array} [W]');
legend('Location','best');

%% Summary table
Parameters = ["Length (m)"; "Height (m)"; "Thickness (m)"; ...
              "Efficiency (%)"; "Fin Effectiveness"; ...
              "Array Effectiveness"; "Array Q (W)"; ...
              "Array Mass (kg)"; "Array Q/Mass (W/kg)"];
Value = [L_opt; H_opt; T_opt; eta_opt*100; fin_effectiveness; ...
         overall_effectiveness; Q_array; M_array; Q_array/M_array];
fprintf('\n=== Final Optimum Fin Parameters ===\n');
disp(table(Parameters, Value));
