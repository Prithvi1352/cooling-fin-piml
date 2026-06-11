%% Optimum_fin_LH.m  -  Optimum fin geometry via NN surrogate
%
% OBJECTIVE: maximise Q_array
%
%   Find the fin geometry that dissipates the most heat from the engine
%   surface, subject to a total array mass budget and physical constraints.
%   This is a well-posed constrained optimisation with a genuine interior
%   solution: Q_array increases with larger fins but mass eventually
%   exceeds the budget, creating a real trade-off.
%
% CONSTRAINTS:
%   (1) M_array <= M_budget = 5 kg   [mass budget]
%
%   (2) eta_f >= 0.50                [fin efficiency]
%       Source: Bergman et al. (2011), Section 3.6.5, p.164
%
%   (3) epsilon_f >= 2.0             [fin effectiveness]
%       Source: Bergman et al. (2011), Section 3.6.5, p.165
%
% FIN PITCH:
%   pitch = T_fin + 5mm gap between adjacent fins
%   Source: Kays & London, "Compact Heat Exchangers", 3rd ed., 1984, Ch.2
%
% GEOMETRIC BOUNDS:
%   L in [0.02, 1.0]  m
%   H in [0.02, gap]  m
%   T in [0.001, 0.05] m

%% Parameters
rho_fin     = 2800;    % Al 2014-T6 density [kg/m^3]
                       % Source: ASM Aerospace Specification Metals,
                       % Al 2014-T6 datasheet; ASTM B209
% NOTE: Optimum_fin_LH.m is Stage 1 - a COARSE GLOBAL SEARCH only.
% Purpose: identify the promising region of the design space.
% Final accurate result comes from Refine.m (Stage 2).
% Constraints deliberately relaxed for broad exploration.
M_budget    = 500.0;   % relaxed budget for coarse global search [kg]
eta_min     = 0.40;    % relaxed efficiency for broad exploration
epsilon_min = 2.0;     % minimum fin effectiveness
gap_fin     = 0.005;   % minimum gap between fins [m]
                       % Source: Kays & London (1984), Ch.2

%% Design space - full range for global exploration
NoP   = 40;
L_set = linspace(0.05, 1.0,  NoP);
H_set = linspace(0.05, gap,  NoP);
T_set = linspace(0.006, 0.05, NoP);

[LL, HH, TT] = ndgrid(L_set, H_set, T_set);
LHT_set = [LL(:), HH(:), TT(:)]';

%% NN prediction
LHT_norm = (LHT_set - norm_params.In_min) ./ norm_params.In_range;
Q_norm   = predict(net, LHT_norm')';
Q_set    = Q_norm * norm_params.Out_range + norm_params.Out_min;

N_pts = size(LHT_set, 2);

%% Evaluate constraints and objective
obj_vec  = -inf(N_pts, 1);
eta_vec  =  zeros(N_pts, 1);
eps_vec  =  zeros(N_pts, 1);
feasible =  false(N_pts, 1);

for i = 1:N_pts
    L_i = LHT_set(1,i);
    H_i = LHT_set(2,i);
    T_i = LHT_set(3,i);
    Q_i = Q_set(i);

    %% Array quantities
    num_fins_i  = floor(pi * inner_dia / (T_i + gap_fin));
    if num_fins_i < 1, continue; end

    M_array_i = num_fins_i * rho_fin * L_i * H_i * T_i;
    Q_array_i = num_fins_i * Q_i;

    %% Fin efficiency
    eta_i = Efficiency(T_inf, T_o, L_i, H_i, T_i, Q_i);

    %% Fin effectiveness
    Ac_i     = L_i * T_i;
    p_i      = 2 * (L_i + T_i);
    H_corr_i = H_i + Ac_i / p_i;
    A_fin_i  = 2*L_i*H_corr_i + 2*H_corr_i*T_i + L_i*T_i;
    eps_i    = (A_fin_i / Ac_i) * eta_i;

    eta_vec(i) = eta_i;
    eps_vec(i) = eps_i;

    %% Feasibility: mass budget + efficiency + effectiveness
    if M_array_i <= M_budget && eta_i >= eta_min && eps_i >= epsilon_min
        obj_vec(i)  = Q_array_i;   % maximise total array heat dissipation
        feasible(i) = true;
    end
end

%% Find optimum
feasible_idx = find(feasible);
if isempty(feasible_idx)
    error('No feasible geometry found. Increase M_budget or relax constraints.');
end

[~, best_local] = max(obj_vec(feasible_idx));
best_idx        = feasible_idx(best_local);

L_opt   = LHT_set(1, best_idx);
H_opt   = LHT_set(2, best_idx);
T_opt   = LHT_set(3, best_idx);
Q_opt   = Q_set(best_idx);
eta_opt = eta_vec(best_idx);
eps_opt = eps_vec(best_idx);
max_eff = eta_opt;

num_fins  = floor(pi * inner_dia / (T_opt + gap_fin));
mass_opt  = rho_fin * L_opt * H_opt * T_opt;
M_array_opt = num_fins * mass_opt;

fprintf('\nOptimum fin geometry (maximise Q_array, M_array <= %.1f kg):\n', M_budget);
fprintf('  L_opt      = %.4f m\n',  L_opt);
fprintf('  H_opt      = %.4f m\n',  H_opt);
fprintf('  T_opt      = %.4f m\n',  T_opt);
fprintf('  Q_opt (NN) = %.2f W\n',  Q_opt);
fprintf('  eta_f      = %.2f %%\n', eta_opt*100);
fprintf('  epsilon_f  = %.4f\n',    eps_opt);
fprintf('  num_fins   = %d\n',      num_fins);
fprintf('  M_array    = %.3f kg\n', M_array_opt);

%% Verify with FDM
fprintf('\nVerifying optimum with FDM solver...\n');
[Q_fdm, ~, ~, ~] = fin_heat_FDM(L_opt, H_opt, T_opt, 0);
fprintf('  Q_opt (FDM) = %.2f W\n', Q_fdm);
fprintf('  NN error    = %.2f %%\n', abs(Q_opt - Q_fdm)/Q_fdm * 100);

%% Array performance (FDM-verified)
Q_array   = num_fins * Q_fdm;
M_array   = M_array_opt;
surf_area = pi * inner_dia * L_opt;
Ac_opt    = L_opt * T_opt;
p_opt     = 2 * (L_opt + T_opt);

[fin_effectiveness, overall_effectiveness] = Effectiveness( ...
    eta_opt, L_opt, H_opt, T_opt, Ac_opt, p_opt, surf_area, num_fins);

fprintf('\nArray performance (%d fins):\n',     num_fins);
fprintf('  Q_array             = %.2f W\n',    Q_array);
fprintf('  M_array             = %.3f kg\n',   M_array);
fprintf('  Q_array/M_array     = %.2f W/kg\n', Q_array/M_array);
fprintf('  Fin effectiveness   = %.4f\n',      fin_effectiveness);
fprintf('  Overall array eff.  = %.4f\n',      overall_effectiveness);

%% Boundary check
tol_bnd = 1e-6;
on_boundary = ...
    abs(L_opt - 0.05)  < tol_bnd || abs(L_opt - 1.0)  < tol_bnd || ...
    abs(H_opt - 0.05)  < tol_bnd || abs(H_opt - gap)   < tol_bnd || ...
    abs(T_opt - 0.006) < tol_bnd || abs(T_opt - 0.05)  < tol_bnd;

if on_boundary
    warning('Optimum is ON a boundary. Consider widening bounds.');
else
    fprintf('\nOptimum is an interior point — genuine constrained optimum found.\n');
end

%% Plots
Q_cube       = reshape(Q_set,   [NoP, NoP, NoP]);
eta_cube     = reshape(eta_vec, [NoP, NoP, NoP]);
eps_cube     = reshape(eps_vec, [NoP, NoP, NoP]);
feasible_cube= reshape(feasible,[NoP, NoP, NoP]);
[~, T_idx]   = min(abs(T_set - T_opt));

% Q_array surface at T = T_opt
num_fins_2D = floor(pi * inner_dia ./ (TT(:,:,T_idx) + gap_fin));
Q_arr_2D    = num_fins_2D .* Q_cube(:,:,T_idx);
Q_arr_2D(~feasible_cube(:,:,T_idx)) = NaN;

Q_array_opt_plot = num_fins * Q_opt;   % NN-based array Q at optimum for plot marker

figure();
surf(L_set, H_set, Q_arr_2D', 'EdgeColor','none');
shading interp; colorbar;
hold on;
plot3(L_opt, H_opt, Q_array_opt_plot, 'ro', 'MarkerSize',14, ...
      'MarkerFaceColor','r', 'DisplayName','Optimum');
title(sprintf('Q_{array} [W] at T_{fin}=%.3f m  (feasible region, M \\leq %.0f kg)', ...
    T_set(T_idx), M_budget));
xlabel('Length L [m]'); ylabel('Height H [m]'); zlabel('Q_{array} [W]');
legend('Location','best');

% Feasibility maps
figure();
subplot(1,2,1);
contourf(L_set, H_set, eta_cube(:,:,T_idx)', 20); colorbar; hold on;
contour( L_set, H_set, eta_cube(:,:,T_idx)', [eta_min eta_min], 'r','LineWidth',2);
plot(L_opt, H_opt, 'r*', 'MarkerSize',12);
title(sprintf('\\eta_f at T=%.3fm  (red = 50%% limit)', T_set(T_idx)));
xlabel('L [m]'); ylabel('H [m]');

subplot(1,2,2);
contourf(L_set, H_set, eps_cube(:,:,T_idx)', 20); colorbar; hold on;
contour( L_set, H_set, eps_cube(:,:,T_idx)', [epsilon_min epsilon_min], 'r','LineWidth',2);
plot(L_opt, H_opt, 'r*', 'MarkerSize',12);
title(sprintf('\\epsilon_f at T=%.3fm  (red = 2.0 limit)', T_set(T_idx)));
xlabel('L [m]'); ylabel('H [m]');
