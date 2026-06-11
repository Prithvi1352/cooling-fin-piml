%% MAIN.m
%% Optimisation of Aircraft Engine Cooling Fin Geometry
%% Material: Aluminium Alloy 2014-T6  (k=160 W/mK, rho=2800 kg/m3)
%% Using FDM + Neural Network Surrogate with Adaptive Refinement
%
% WORKFLOW:
%   1. Single FDM solve at nominal geometry (verify solver)
%   2. Generate 3D (L,H,T) dataset via FDM -- % run Data.m   % data already generated -- uncomment only to regenerate ONCE
%   3. Train global NN surrogate on full design space dataset
%   4. Global optimisation: identify promising region
%   5. Adaptive refinement: dense FDM sampling in promising region,
%      train local surrogate, re-optimise for reliable result
%
% AUTHORS: Prithvi Naga Simha

%% Fixed thermal parameters
k_fin  = 160;    % Al 2014-T6 [W/(m.K)] -- ASTM B209, ASM Al 2014-T6 datasheet
T_inf  = 25;
T_o    = 500;

%% Nominal fin geometry
L_fin  = 0.08;
H_fin  = 0.10;
T_fin  = 0.005;

%% Engine geometry
outer_dia  = 3.404;
inner_dia  = 0.8 * outer_dia;
gap        = outer_dia - inner_dia;

fprintf('=== Aircraft Engine Cooling Fin Optimisation ===\n');
fprintf('Engine: outer dia = %.3f m, inner dia = %.3f m, gap = %.4f m\n', ...
    outer_dia, inner_dia, gap);

%% Step 1: Nominal FDM solve
h = Forced_Convection(T_inf, T_o, L_fin);
fprintf('\nNominal geometry (L=%.3f, H=%.3f, T=%.3f m):\n', L_fin, H_fin, T_fin);
fprintf('  h = %.2f W/(m^2.K)\n', h);
[Q_nom, ~, ~, ~] = fin_heat_FDM(L_fin, H_fin, T_fin, 1);
fprintf('  Q = %.2f W\n', Q_nom);

%% Step 2: Data generation (run ONCE, then comment out)
% run Data.m   % data already generated -- uncomment only to regenerate

%% Step 3: Global NN surrogate
run Training_NN.m

%% Step 4: Global optimisation (identifies promising region)
run Optimum_fin_LH.m

%% Step 5: Adaptive refinement + local surrogate + final optimum
run Refine.m

%% Plots
run Plots.m
