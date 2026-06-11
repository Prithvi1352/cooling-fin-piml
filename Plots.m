%% Plots.m  -  Visualisation of FDM data and optimisation results
%
% Uses workspace variables set by Training_NN.m, Optimum_fin_LH.m
% and Refine.m. Must be run after all three.

%% 1. FDM training data: Q vs Height at mid T_fin slice
FDM_Input  = load('Input.csv');   % 3 x 8000
FDM_Output = load('Output.csv');  % 1 x 8000

T_unique = unique(FDM_Input(3,:));
T_mid    = T_unique(round(length(T_unique)/2));
mask     = abs(FDM_Input(3,:) - T_mid) < 1e-6;

L_slice    = FDM_Input(1, mask);
H_slice    = FDM_Input(2, mask);
Q_slice    = FDM_Output(mask);
L_unique_s = unique(L_slice);

figure();
stride = max(1, floor(length(L_unique_s)/8));  % plot ~8 lines max for clarity
for i = 1:stride:length(L_unique_s)
    lmask = abs(L_slice - L_unique_s(i)) < 1e-6;
    [H_sorted, si] = sort(H_slice(lmask));
    Q_sorted = Q_slice(lmask); Q_sorted = Q_sorted(si);
    plot(H_sorted, Q_sorted, 'DisplayName', sprintf('L=%.2fm', L_unique_s(i)));
    hold on;
end
hold off;
lgd = legend('NumColumns',2); lgd.Title.String = 'Length [m]';
title(sprintf('FDM training data: Q vs H at T_{fin}=%.3f m', T_mid));
xlabel('Height [m]'); ylabel('Q [W]'); grid on;

%% 2. Global NN parity plot (training vs test)
% Already plotted in Training_NN.m — skip here to avoid duplication

%% 3. Refined region: Q_array surface at T = T_opt from local surrogate
% Variables Q_loc_cube, L_loc, H_loc, T_loc, T_loc_idx, feas_cube,
% num_fins, gap_fin set by Refine.m
if exist('Q_loc_cube','var') && exist('L_loc','var')
    [~, T_loc_idx_p] = min(abs(T_loc - T_opt));
    num_fins_2D_p = floor(pi * inner_dia ./ ...
        (repmat(reshape(T_loc(T_loc_idx_p),1,1), ...
        length(L_loc), length(H_loc)) + gap_fin));
    Q_arr_plot = num_fins_2D_p .* Q_loc_cube(:,:,T_loc_idx_p);
    Q_arr_plot(~feas_cube(:,:,T_loc_idx_p)) = NaN;

    figure();
    surf(L_loc, H_loc, Q_arr_plot', 'EdgeColor','none');
    shading interp; colorbar; hold on;
    plot3(L_opt, H_opt, num_fins*Q_opt, 'ro', 'MarkerSize',14, ...
          'MarkerFaceColor','r', 'DisplayName','Optimum');
    title(sprintf('Local surrogate Q_{array} [W] at T_{fin}=%.3fm', T_loc(T_loc_idx_p)));
    xlabel('L [m]'); ylabel('H [m]'); zlabel('Q_{array} [W]');
    legend('Location','best');
end

%% 4. Temperature distribution at optimum geometry
if exist('L_opt','var')
    fprintf('Plotting temperature field at optimum geometry...\n');
    fin_heat_FDM(L_opt, H_opt, T_opt, 1);
end
