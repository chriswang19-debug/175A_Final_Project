%% MAE 271A project: bootstrap PF, exact reduced-state KF, 4-state EKF
%  Sections follow the project packet:
%    0    Setup: parameters, regimes, study settings (Section 3)
%    4.1  Bayesian filtering and Monte Carlo: PF particle-count/replicate study (A, F)
%    4.2  Exact KF benchmark: PF vs KF on the fixed regime-A data, EKF = KF check
%    4.3  EKF and nonlinear regimes: PF cloud vs EKF ellipse (E, F); close-pass study (D)
%    4.4  Controlled evaluation: RMSE, ANEES, coverage, paired bootstrap CI (A, E, F)
%    Q3   Drag: one-step EKF mean-speed error vs exact moment propagation
%    Local functions (models, filters, resampling, bootstrap, helpers) at the end
%  Every random draw is seeded inside its own section, so sections can be run
%  in any order (after Section 0) and give the same numbers.
clear; clc; close all;

%% ======================= 0. Setup (Section 3) =======================
P.dt = 0.1;
P.T  = 100;
P.b  = [0; 0];
P.a  = zeros(1, P.T);
P.m0 = [4; 2; 0; 2];                 % [x; y; theta; v]

Qbase = diag([0.02 0.02 0.015 0.05].^2);   % per step
Rbase = diag([1.5 1.5 0.25].^2);
P0fun = @(sTh) diag([0.5 0.5 sTh 0.2].^2);

% A: exact baseline, turning, deterministic heading
QA = Qbase;  QA(3,3) = 0;
regA = struct('name','A', 'omega',0.8*ones(1,P.T), 'alpha',0, 'beta',0, ...
              'P0',P0fun(0), 'Q',QA, 'R',Rbase);
% E: combined drag + range, sigma_theta = 0.35 (mildly nonlinear)
regE = struct('name','E', 'omega',0.8*ones(1,P.T), 'alpha',0.08, 'beta',1, ...
              'P0',P0fun(0.35), 'Q',Qbase, 'R',Rbase);
% F: stress test, sigma_theta = 1, weak GPS
regF = struct('name','F', 'omega',0.8*ones(1,P.T), 'alpha',0.08, 'beta',1, ...
              'P0',P0fun(1), 'Q',Qbase, 'R',diag([6 6 0.25].^2));
% D (close pass): straight, beacon moved onto the path; beta = 0 uses the same data
PD = P;  PD.b = [8; 2.5];
regD1 = struct('name','D', 'omega',zeros(1,P.T), 'alpha',0, 'beta',1, ...
               'P0',P0fun(0.35), 'Q',Qbase, 'R',Rbase);
regD0 = regD1;  regD0.beta = 0;

% study settings
Nlist = [500 2000 5000];             % particle counts (4.1, 4.2)
L     = 50;                          % PF replicates on one data set (>= 20)
ks    = 50;                          % selected time for the replicate table
Nmain = 2000;                        % particles for main comparisons
M     = 100;                         % independent trajectories (4.3 close pass, 4.4)
B     = 10000;                       % bootstrap resamples (4.4)
ciLevel = 0.95;
chi95   = -2*log(0.05);              % chi2, 2 dof, 95% point
chiBand = [162.728 241.058] / 100;   % chi2, 200 dof, 2.5/97.5% points, / M (M = 100)

%% ============ 4.1 Bayesian filtering and Monte Carlo (A, F) ============
% One fixed observation sequence per regime; L PF replicates that differ only
% in the algorithmic seed. Their spread is the Monte Carlo (algorithmic)
% variability conditional on the data, not the posterior covariance.
repReg = [regA regF];
rep = struct('name', {}, 'Y', {}, 'mbar', {}, 'mcStd', {}, 'NeffCurve', {});
for r = 1:numel(repReg)
    G = repReg(r);
    rng(r);                           % data seed (A: 1, F: 2)
    [~, Y] = simulate(P, G);

    fprintf('\n[4.1] Regime %s, k = %d, L = %d   (columns: x, y, theta, v)\n', ...
            G.name, ks, L);
    mbarAll = zeros(4, P.T, numel(Nlist));
    stdAll  = zeros(4, P.T, numel(Nlist));
    NeffCurve = zeros(numel(Nlist), P.T);
    for n = 1:numel(Nlist)
        N = Nlist(n);
        est  = zeros(4, P.T, L);
        neff = zeros(L, P.T);
        for l = 1:L
            rng(1000 + l);            % only the filter randomness changes
            [est(:,:,l), ~, neff(l,:)] = particleFilter(Y, N, P, G);
        end
        mbar  = mean(est, 3);         % heading is unwrapped: ordinary average
        mcVar = var(est, 0, 3);
        mbarAll(:,:,n) = mbar;
        stdAll(:,:,n)  = sqrt(mcVar);
        NeffCurve(n,:) = mean(neff, 1) / N;

        fprintf('N = %d, mean Neff/N = %.3f\n', N, mean(neff(:))/N);
        fprintf('  replicate average  %11.3e %11.3e %11.3e %11.3e\n', mbar(:,ks));
        fprintf('  MC variance        %11.3e %11.3e %11.3e %11.3e\n', mcVar(:,ks));
        fprintf('  MC std * sqrt(N)   %11.3e %11.3e %11.3e %11.3e\n', ...
                stdAll(:,ks,n)*sqrt(N));
    end
    rep(r) = struct('name', G.name, 'Y', Y, 'mbar', mbarAll, 'mcStd', stdAll, ...
                    'NeffCurve', NeffCurve);

    figure;
    plot(1:P.T, NeffCurve); hold on; plot([1 P.T], [0.5 0.5], 'k--');
    xlabel('k'); ylabel('mean N_{eff}/N'); title(['4.1: Regime ' G.name]);
    legend('N = 500', 'N = 2000', 'N = 5000', 'resampling threshold');
end

%% ============ 4.2 Exact KF benchmark (fixed regime-A data) ============
% Uses the regime-A replicates from 4.1 (same observations).
RA  = rep(strcmp({rep.name}, 'A'));
mKF = reducedKF(RA.Y, P, regA);
gap    = zeros(numel(Nlist), 2, P.T);  % replicate average minus KF (x, y)
spread = zeros(numel(Nlist), 2, P.T);  % replicate std (x, y)
fprintf('\n[4.2] Regime A, k = %d: replicate average vs exact KF (x, y, theta, v)\n', ks);
for n = 1:numel(Nlist)
    bias = RA.mbar(:,:,n) - mKF;
    gap(n,:,:)    = reshape(bias(1:2,:), 1, 2, P.T);
    spread(n,:,:) = reshape(RA.mcStd(1:2,:,n), 1, 2, P.T);
    fprintf('N = %d\n', Nlist(n));
    fprintf('  average minus KF   %11.3e %11.3e %11.3e %11.3e\n', bias(:,ks));
    fprintf('  std err of average %11.3e %11.3e %11.3e %11.3e\n', RA.mcStd(:,ks,n)/sqrt(L));
end

figure;
lab = {'x', 'y'};
for c = 1:2
    subplot(2,2,c);
    plot(1:P.T, reshape(gap(:,c,:), numel(Nlist), P.T));
    title(['4.2: replicate average - KF, ' lab{c}]); xlabel('k');
    legend('N = 500', 'N = 2000', 'N = 5000');
    subplot(2,2,c+2);
    plot(1:P.T, reshape(spread(:,c,:), numel(Nlist), P.T));
    title(['4.2: replicate std, ' lab{c}]); xlabel('k');
end

rmsT = @(a) sqrt(mean(a.^2, 3));       % RMS over time
sp = rmsT(spread);                     % numel(Nlist) x 2
fprintf('\n[4.2] Over all k (x, y):\n');
for n = 1:numel(Nlist)
    se = spread(n,:,:) / sqrt(L);
    inside = mean(abs(gap(n,:,:)) <= 2*se, 3);
    fprintf(['  N = %4d  RMS gap %.2e %.2e   RMS std %.2e %.2e' ...
             '   |gap|<=2SE %.2f %.2f\n'], Nlist(n), ...
            rmsT(gap(n,:,:)), sp(n,:), inside);
end
fprintf('  std(500)/std(5000) = %.2f %.2f (theory %.2f)\n', ...
        sp(1,:)./sp(end,:), sqrt(10));

[mE, PE] = ekf(RA.Y, P, regA);         % 4-state EKF vs reduced KF
fprintf('  max |EKF - KF| over x, y, v: %.2e\n', ...
        max(max(abs(mE([1 2 4],:) - mKF([1 2 4],:)))));
fprintf('  max |heading row/column of EKF covariance|: %.2e\n', ...
        max(max(abs(PE(3,:,:)), [], 3)));

%% ============ 4.3 EKF and nonlinear regimes ============
% (a) PF particle cloud vs EKF Gaussian: E (mildly nonlinear) and F (stress)
regPlot = [regE regF];
tsel = [10 50 100];
th = linspace(0, 2*pi, 200);
for r = 1:numel(regPlot)
    G = regPlot(r);
    rng(7000 + r);
    [Xtrue, Y] = simulate(P, G);
    rng(7100 + r);
    [xhat, Pk, ~, snap] = particleFilter(Y, Nmain, P, G, tsel);
    [mE, PE] = ekf(Y, P, G);

    figure;
    fprintf('\n[4.3] Regime %s: PF vs. EKF (position)\n', G.name);
    for i = 1:numel(tsel)
        k = tsel(i);
        sn = snap([snap.k] == k);
        Xd = sn.X(:, systematicResample(sn.w));      % equal-weight draw for display
        subplot(1, numel(tsel), i); hold on;
        plot(Xd(1,:), Xd(2,:), '.', 'Color', [0.7 0.7 0.7], 'MarkerSize', 4);
        el = mE(1:2,k) + chol(PE(1:2,1:2,k) * chi95, 'lower') * [cos(th); sin(th)];
        plot(el(1,:), el(2,:), 'r', 'LineWidth', 1.5);
        plot(xhat(1,k), xhat(2,k), 'b+', 'MarkerSize', 10);
        plot(mE(1,k), mE(2,k), 'rx', 'MarkerSize', 10);
        plot(Xtrue(1,k), Xtrue(2,k), 'k*', 'MarkerSize', 10);
        axis equal; grid on; xlabel('x'); ylabel('y');
        title(sprintf('4.3: Regime %s, k = %d', G.name, k));
        if i == 1, legend('PF particles', 'EKF 95% ellipse', 'PF mean', 'EKF mean', 'truth'); end

        fprintf('  k = %3d  |mean diff| = %.3f m   sqrt(eig) PF: %.3f %.3f   EKF: %.3f %.3f\n', ...
                k, norm(xhat(1:2,k) - mE(1:2,k)), ...
                sqrt(sort(eig(Pk(1:2,1:2,k)), 'descend')), ...
                sqrt(sort(eig(PE(1:2,1:2,k)), 'descend')));
    end
end

% (b) Close-pass study: regime D, straight, b = (8, 2.5), beta = 1 vs beta = 0
sdRad = zeros(2, M, P.T);  sdTan = zeros(2, M, P.T);
minTrue = zeros(M,1);  nzero = 0;  minPred = inf;
for j = 1:M
    rng(11000 + j);
    [Xtrue, Y] = simulate(PD, regD1);
    minTrue(j) = min(hypot(Xtrue(1,:) - PD.b(1), Xtrue(2,:) - PD.b(2)));
    for q = 1:2
        Gq = {regD1, regD0};  Gq = Gq{q};
        [mq, Cq, info] = ekf(Y, PD, Gq);
        nzero = nzero + info.nzero;  minPred = min(minPred, info.minr);
        for k = 1:P.T
            u = (mq(1:2,k) - PD.b) / norm(mq(1:2,k) - PD.b);
            t = [-u(2); u(1)];
            sdRad(q,j,k) = sqrt(u' * Cq(1:2,1:2,k) * u);
            sdTan(q,j,k) = sqrt(t' * Cq(1:2,1:2,k) * t);
        end
    end
end
fprintf('\n[4.3] Close pass: closest true approach per trajectory: min %.3f, median %.3f m\n', ...
        min(minTrue), median(minTrue));
fprintf('  smallest predicted range seen by the EKF: %.4f m\n', minPred);
fprintf('  steps with r < 1e-9 (zero gradient used): %d\n', nzero);
for k = [20 80]
    fprintf('  k = %2d  radial std  beta=1: %.3f  beta=0: %.3f | tangential  beta=1: %.3f  beta=0: %.3f\n', k, ...
            mean(sdRad(1,:,k)), mean(sdRad(2,:,k)), mean(sdTan(1,:,k)), mean(sdTan(2,:,k)));
end
figure;
plot(1:P.T, squeeze(mean(sdRad(1,:,:),2)), 'b-',  1:P.T, squeeze(mean(sdRad(2,:,:),2)), 'b--', ...
     1:P.T, squeeze(mean(sdTan(1,:,:),2)), 'r-',  1:P.T, squeeze(mean(sdTan(2,:,:),2)), 'r--');
hold on; plot([20 20], ylim, 'k:');
xlabel('k'); ylabel('EKF posterior std (m), mean over trajectories');
legend('radial, \beta = 1', 'radial, \beta = 0', 'tangential, \beta = 1', ...
       'tangential, \beta = 0', 'closest pass');
title('4.3: Close pass, regime D, b = (8, 2.5)');

%% ============ 4.4 Controlled evaluation (A, E, F) ============
% Every filter runs on the same simulated trajectory and observations
% (common random numbers), so per-trajectory errors are paired across filters.
evalReg = [regA regE regF];
seedId  = [1 3 2];                    % data/filter seed offsets per regime
summ = struct('reg', {}, 'pair', {}, 'delta', {}, 'ci', {}, 'rmse', {});

for r = 1:numel(evalReg)
    G = evalReg(r);
    isA = strcmp(G.name, 'A');
    fn = {'PF', 'EKF'};
    if isA, fn{end+1} = 'KF'; end     % exact posterior mean in regime A
    nf = numel(fn);

    err  = zeros(2, P.T, M, nf);      % position error  xhat - x
    Pxy  = zeros(2, 2, P.T, M, nf);   % filter's 2x2 position covariance
    for j = 1:M
        s = seedId(r);
        rng(5000 + 1000*s + j);       % data seed (shared by all filters)
        [Xtrue, Y] = simulate(P, G);
        rng(9000 + 1000*s + j);       % PF algorithmic seed
        [xP, PP] = particleFilter(Y, Nmain, P, G);
        [xE, PE] = ekf(Y, P, G);
        est = {xP(1:2,:), xE(1:2,:)};
        cov = {PP(1:2,1:2,:), PE(1:2,1:2,:)};
        if isA
            [xK, PK] = reducedKF(Y, P, G);
            est{3} = xK(1:2,:);  cov{3} = PK;
        end
        for a = 1:nf
            err(:,:,j,a)   = est{a} - Xtrue(1:2,:);
            Pxy(:,:,:,j,a) = cov{a};
        end
    end

    % squared error and NEES, size T x M x nf
    se2  = reshape(sum(err.^2, 1), P.T, M, nf);
    nees = zeros(P.T, M, nf);
    for a = 1:nf
        for j = 1:M
            for k = 1:P.T
                e = err(:,k,j,a);
                nees(k,j,a) = e' * (Pxy(:,:,k,j,a) \ e);
            end
        end
    end
    d = reshape(mean(se2, 1), M, nf);          % d_j^(a) = T^-1 sum_k ||e||^2

    fprintf('\n[4.4] Regime %s, N = %d, M = %d\n', G.name, Nmain, M);
    for a = 1:nf
        fprintf('  %-3s  position RMSE %.4f m   mean ANEES %.3f (nominal 2)   95%% coverage %.3f\n', ...
                fn{a}, sqrt(mean(d(:,a))), mean(mean(nees(:,:,a))), ...
                mean(mean(nees(:,:,a) <= chi95)));
    end

    % paired bootstrap over whole trajectories
    pairs = [1 2];                             % PF - EKF
    if isA, pairs = [1 2; 1 3; 2 3]; end       % also PF - KF, EKF - KF
    fprintf('  Paired bootstrap of RMSE difference (B = %d, %.0f%% percentile CI):\n', ...
            B, 100*ciLevel);
    for p = 1:size(pairs, 1)
        ia = pairs(p,1);  ib = pairs(p,2);
        rng(20000 + 100*seedId(r) + p);        % bootstrap seed
        [delta, ci, seBoot, seUnp] = pairedBootstrap(d(:,ia), d(:,ib), B, ciLevel);
        rmseRef = sqrt(mean(d(:,ib)));
        if diff(ci) < 1e-9
            verdict = 'identical to numerical precision';
        elseif ci(1) > 0 || ci(2) < 0
            verdict = 'CI excludes 0';
        else
            verdict = 'CI contains 0: not resolved';
        end
        fprintf(['    %s - %s: %+.4f m (%+.2f%% of %s RMSE)   CI [%+.4f, %+.4f]   ' ...
                 'SE %.4f (unpaired %.4f)   %s\n'], fn{ia}, fn{ib}, delta, ...
                100*delta/rmseRef, fn{ib}, ci, seBoot, seUnp, verdict);
        summ(end+1) = struct('reg', G.name, 'pair', [fn{ia} '-' fn{ib}], ...
                             'delta', delta, 'ci', ci, 'rmse', rmseRef);
    end

    % --- per-k RMSE (unconditional) vs filter-predicted RMS error (conditional)
    figure;
    sty = {'b-', 'r--', 'k:'};
    subplot(2,1,1); hold on;
    for a = 1:nf
        plot(1:P.T, sqrt(mean(se2(:,:,a), 2)), sty{a}, 'LineWidth', 1.2);
    end
    for a = 1:nf                               % sqrt(mean_j tr P_xy)
        trP = reshape(Pxy(1,1,:,:,a) + Pxy(2,2,:,:,a), P.T, M);
        plot(1:P.T, sqrt(mean(trP, 2)), sty{a}, 'LineWidth', 0.6, ...
             'Color', 0.55*[1 1 1] + 0.45*(a==1)*[0 0 1] + 0.45*(a==2)*[1 0 0]);
    end
    ylabel('position error (m)');
    legend([strcat(fn, ' RMSE_k'), strcat(fn, ' sqrt(mean tr P)')], 'Location', 'northeast');
    title(sprintf('4.4: Regime %s, realized RMSE vs predicted, M = %d', G.name, M));
    subplot(2,1,2); hold on;
    for a = 1:nf
        plot(1:P.T, mean(nees(:,:,a), 2), sty{a}, 'LineWidth', 1.2);
    end
    plot([1 P.T], chiBand(1)*[1 1], 'k--', [1 P.T], chiBand(2)*[1 1], 'k--');
    xlabel('k'); ylabel('ANEES_k'); legend([fn, {'95% band'}]);

    % --- representative trajectory: PF d_j closest to its median
    [~, jr] = min(abs(d(:,1) - median(d(:,1))));
    figure;
    lab = {'x', 'y'};
    kk = 1:P.T;
    for c = 1:2
        subplot(3,1,c); hold on;
        sP = 2*sqrt(reshape(Pxy(c,c,:,jr,1), 1, P.T));
        sE = 2*sqrt(reshape(Pxy(c,c,:,jr,2), 1, P.T));
        h = fill([kk fliplr(kk)], [sP -fliplr(sP)], [0.82 0.87 1], 'EdgeColor', 'none');
        hb = plot(kk, sE, 'r:', kk, -sE, 'r:');
        h(2) = hb(1);
        h(3) = plot(kk, err(c,:,jr,1), 'b-', 'LineWidth', 1.2);
        h(4) = plot(kk, err(c,:,jr,2), 'r--', 'LineWidth', 1.2);
        names = {'PF \pm2\sigma', 'EKF \pm2\sigma', 'PF', 'EKF'};
        if isA
            h(5) = plot(kk, err(c,:,jr,3), 'k:', 'LineWidth', 1.2);
            names{5} = 'KF';
        end
        plot([1 P.T], [0 0], 'k-', 'LineWidth', 0.3);
        ylabel(['e_' lab{c} ' (m)']);
        if c == 1
            title({sprintf('4.4: Regime %s, trajectory j = %d (PF d_j nearest median)', G.name, jr), ...
                   'single-run \pm2\sigma bands: illustration, not a consistency test'});
            legend(h, names, 'Location', 'eastoutside');
        end
    end
    % across-run spread of ||e_k|| for PF and EKF (central 90%)
    subplot(3,1,3); hold on;
    qP = quantRows(sqrt(se2(:,:,1)), [0.05 0.5 0.95]);
    qE = quantRows(sqrt(se2(:,:,2)), [0.05 0.5 0.95]);
    h = fill([kk fliplr(kk)], [qP(:,1)' fliplr(qP(:,3)')], [0.82 0.87 1], 'EdgeColor', 'none');
    hb = plot(kk, qE(:,1), 'r:', kk, qE(:,3), 'r:');
    h(2) = hb(1);
    h(3) = plot(kk, qP(:,2), 'b-', 'LineWidth', 1.2);
    h(4) = plot(kk, qE(:,2), 'r--', 'LineWidth', 1.2);
    xlabel('k'); ylabel('||e_k|| (m)');
    legend(h, {'PF 5-95% over runs', 'EKF 5-95% over runs', 'PF median', 'EKF median'}, ...
           'Location', 'eastoutside');
end

% --- summary: RMSE differences with paired-bootstrap CIs, one panel per regime
% (separate x-axes: the regime-F gap would otherwise hide the A and E intervals)
figure;
rn = unique({summ.reg}, 'stable');
for g = 1:numel(rn)
    S = summ(strcmp({summ.reg}, rn{g}));
    subplot(numel(rn), 1, g); hold on;
    for i = 1:numel(S)
        plot(1e3*S(i).ci, [i i], 'b-', 'LineWidth', 2);
        plot(1e3*S(i).delta, i, 'ko', 'MarkerFaceColor', 'k');
    end
    set(gca, 'YTick', 1:numel(S), 'YTickLabel', {S.pair});
    ylim([0.5 numel(S)+0.5]);
    xl = xlim;  xl = [min(xl(1), -0.1) max(xl(2), 0.1)];  xlim(xl);
    plot([0 0], ylim, 'k--');
    ylabel(['Regime ' rn{g}]);
    if g == 1
        title(sprintf('4.4: Pooled RMSE difference, paired bootstrap %.0f%% CI (M = %d)', ...
                      100*ciLevel, M));
    end
end
xlabel('RMSE difference (mm)');

%% ============ Q3: one-step mean-speed error of the EKF prediction ============
% Measurement-free, one-step prediction of speed only. Both methods start from
% the same input distribution v ~ N(mu, s^2) (the filtered speed marginal).
%   exact : E[v+] = mu + dt*a - alpha*dt*E[v|v|]        (+ E[w] = 0)
%   EKF   : m+    = mu + dt*a - alpha*dt*mu|mu|
%   error = m+ - E[v+] = alpha*dt*(E[v|v|] - mu|mu|)
%         = alpha*dt*(s^2 - 2E[v^2 1{v<0}])  for mu >= 0
%   negligible negative tail  =>  error ~ +alpha*dt*s^2 > 0 (EKF over-predicts speed)
alpha = regE.alpha;  dt = P.dt;  a1 = P.a(1);  sw = sqrt(Qbase(4,4));
cases = [2.0 0.2; 2.0 0.5; 0.8 0.2; 0.8 0.4; 0.2 0.4];   % [mu s]
Ns = 2e7;  chunk = 1e6;                                     % Monte Carlo samples
rng(31000);
fprintf('\n[Q3] One-step mean-speed error, EKF minus exact (alpha = %.2f, dt = %.1f, sw = %.2f)\n', ...
        alpha, dt, sw);
fprintf(['   mu     s   P(v<0)   alpha*dt*s^2   exact Gaussian   sample-based ' ...
         '(+-SE)        z = sample/SE\n']);
res = zeros(size(cases,1), 4);
for c = 1:size(cases,1)
    mu = cases(c,1);  s = cases(c,2);
    mEKF = mu + dt*a1 - alpha*dt*mu*abs(mu);
    % sample-based exact prediction: propagate samples through f, add process noise
    S1 = 0;  S2 = 0;
    for b = 1:Ns/chunk
        v  = mu + s*randn(chunk,1);
        vp = v + dt*(a1 - alpha*v.*abs(v)) + sw*randn(chunk,1);
        S1 = S1 + sum(vp);  S2 = S2 + sum(vp.^2);
    end
    mS  = S1/Ns;  seS = sqrt((S2/Ns - mS^2)/Ns);
    errS = mEKF - mS;
    % closed form for a Gaussian: E[v|v|] = mu^2 + s^2 - 2 E[v^2 1{v<0}]
    errG = alpha*dt*(s^2 - 2*gaussNegSecondMoment(mu, s));
    errApprox = alpha*dt*s^2;
    pneg = 0.5*erfc(mu/(s*sqrt(2)));
    fprintf('  %4.1f  %4.1f  %7.4f   %+.3e     %+.3e      %+.3e (%.1e)   %5.1f\n', ...
            mu, s, pneg, errApprox, errG, errS, seS, errS/seS);
    res(c,:) = [errApprox errG errS seS];
end

figure; hold on;
sg = linspace(0, 0.55, 100);
for mu = [2.0 0.8 0.2]
    eg = arrayfun(@(s) alpha*dt*(s^2 - 2*gaussNegSecondMoment(mu, s)), sg);
    plot(sg.^2, 1e3*eg, 'LineWidth', 1.2);
end
plot(sg.^2, 1e3*alpha*dt*sg.^2, 'k--');
he = errorbar(cases(:,2).^2, 1e3*res(:,3), 1e3*2*res(:,4), 'ko');
set(he, 'MarkerFaceColor', 'k');
xlabel('input speed variance s^2 (m^2/s^2)');
ylabel('EKF - exact predicted mean speed (mm/s)');
legend('exact Gaussian, \mu = 2.0', 'exact Gaussian, \mu = 0.8', ...
       'exact Gaussian, \mu = 0.2', '\alpha\Deltat s^2 (no negative tail)', ...
       'sample-based \pm2 SE', 'Location', 'northwest');
title('Q3: One-step mean-speed error of the EKF prediction');

%% ======================= Local functions =======================
% ---- model ----
function Xn = fdyn(X, k, P, G)
    th = X(3,:);  v = X(4,:);
    Xn = [X(1,:) + P.dt*v.*cos(th);
          X(2,:) + P.dt*v.*sin(th);
          th     + P.dt*G.omega(k);
          v      + P.dt*(P.a(k) - G.alpha*v.*abs(v))];
end

function Z = hmeas(X, P, beta)
    Z = [X(1,:); X(2,:); beta*hypot(X(1,:) - P.b(1), X(2,:) - P.b(2))];
end

function [X, Y] = simulate(P, G)
    % Q and P0 are diagonal (possibly with zeros), so sqrt gives std devs
    X = zeros(4, P.T);  Y = zeros(3, P.T);
    x = P.m0 + sqrt(G.P0)*randn(4,1);
    for k = 1:P.T
        x = fdyn(x, k, P, G) + sqrt(G.Q)*randn(4,1);
        X(:,k) = x;
        Y(:,k) = hmeas(x, P, G.beta) + sqrt(G.R)*randn(3,1);
    end
end

% ---- filters ----
function [xhat, Pk, Neff, snap] = particleFilter(Y, N, P, G, ksel)
    % bootstrap PF; optional ksel: times at which to save weighted particles
    % (before resampling)
    if nargin < 5, ksel = []; end
    snap = struct('k', {}, 'X', {}, 'w', {});
    LQ = sqrt(G.Q);  sR = sqrt(diag(G.R));
    xhat = zeros(4, P.T);  Pk = zeros(4, 4, P.T);  Neff = zeros(1, P.T);

    X = P.m0 + sqrt(G.P0)*randn(4,N);        % initialize from prior
    w = ones(1,N)/N;

    for k = 1:P.T
        X = fdyn(X, k, P, G) + LQ*randn(4,N);            % propagate
        e = (Y(:,k) - hmeas(X, P, G.beta)) ./ sR;        % scaled residual
        logw = log(w) - 0.5*sum(e.^2, 1);                % weight in logs
        w = exp(logw - max(logw));                       % normalize stably
        w = w / sum(w);

        mu = X*w';                                       % before resampling
        d = X - mu;
        xhat(:,k) = mu;
        Pk(:,:,k) = (d.*w)*d';

        if any(k == ksel)
            snap(end+1) = struct('k', k, 'X', X, 'w', w);
        end

        Neff(k) = 1/sum(w.^2);
        if Neff(k) < N/2
            X = X(:, systematicResample(w));
            w = ones(1,N)/N;
        end
    end
end

function [mf, Cxy] = reducedKF(Y, P, G)
    % Eq. (3): state z = [x; y; v], heading is a known input
    % Cxy: 2x2xT filtered position covariance (for NEES)
    id = [1 2 4];
    z = P.m0(id);  C = G.P0(id,id);  th = P.m0(3);
    Q = G.Q(id,id);  R = G.R(1:2,1:2);
    H = [1 0 0; 0 1 0];
    mf = zeros(4, P.T);  Cxy = zeros(2, 2, P.T);
    for k = 1:P.T
        A = [1 0 P.dt*cos(th); 0 1 P.dt*sin(th); 0 0 1];
        z = A*z + [0; 0; P.dt*P.a(k)];           % predict
        C = A*C*A' + Q;
        th = th + P.dt*G.omega(k);
        S = H*C*H' + R;                          % innovation covariance
        K = C*H' / S;                            % gain
        z = z + K*(Y(1:2,k) - H*z);              % update
        J = eye(3) - K*H;
        C = J*C*J' + K*R*K';                     % Joseph form
        mf(:,k) = [z(1); z(2); th; z(3)];
        Cxy(:,:,k) = C(1:2,1:2);
    end
end

function [mf, Pf, info] = ekf(Y, P, G)
    m = P.m0;  C = G.P0;
    info = struct('nzero', 0, 'minr', inf);
    mf = zeros(4, P.T);  Pf = zeros(4, 4, P.T);
    for k = 1:P.T
        th = m(3);  v = m(4);
        F = [1 0 -P.dt*v*sin(th)  P.dt*cos(th);   % Jacobian at previous mean
             0 1  P.dt*v*cos(th)  P.dt*sin(th);
             0 0  1               0;
             0 0  0               1 - 2*P.dt*G.alpha*abs(v)];
        m = fdyn(m, k, P, G);
        C = F*C*F' + G.Q;

        dx = m(1) - P.b(1);  dy = m(2) - P.b(2);
        r = hypot(dx, dy);
        info.minr = min(info.minr, r);
        u = [0 0];                                 % gradient undefined at r = 0
        if r > 1e-9
            u = [dx dy]/r;
        else
            info.nzero = info.nzero + 1;           % use zero gradient, count it
        end
        H = [1 0 0 0; 0 1 0 0; G.beta*u 0 0];      % Jacobian at predicted mean

        S = H*C*H' + G.R;
        K = C*H' / S;
        m = m + K*(Y(:,k) - hmeas(m, P, G.beta));
        J = eye(4) - K*H;
        C = J*C*J' + K*G.R*K';
        mf(:,k) = m;  Pf(:,:,k) = C;
    end
end

function idx = systematicResample(w)
    N = numel(w);
    c = cumsum(w);  c(end) = 1;
    points = (rand + (0:N-1))/N;
    idx = zeros(1,N);
    i = 1;
    for m = 1:N
        while points(m) > c(i)
            i = i + 1;
        end
        idx(m) = i;
    end
end

% ---- statistics helpers ----
function [delta, ci, seBoot, seUnp] = pairedBootstrap(da, db, B, level)
    % da, db: M x 1 per-trajectory mean squared position errors for two filters
    % on the SAME trajectories. Resample whole trajectories j (rows) jointly,
    % so time correlation within a run and pairing between filters are kept.
    da = da(:);  db = db(:);  M = numel(da);
    delta = sqrt(mean(da)) - sqrt(mean(db));
    idx = randi(M, M, B);                          % one column per resample
    dstar = sqrt(mean(da(idx), 1)) - sqrt(mean(db(idx), 1));
    ci = quantSorted(sort(dstar), [(1-level)/2, (1+level)/2]);   % percentile CI
    seBoot = std(dstar);
    % for comparison only: unpaired resampling (ignores common random numbers)
    idx2 = randi(M, M, B);
    seUnp = std(sqrt(mean(da(idx), 1)) - sqrt(mean(db(idx2), 1)));
end

function q = quantSorted(s, p)
    % linear-interpolated quantiles of an already sorted vector (no toolbox)
    n = numel(s);
    h = (n - 1)*p(:)' + 1;
    lo = floor(h);  hi = min(lo + 1, n);
    q = s(lo) + (h - lo).*(s(hi) - s(lo));
end

function Q = quantRows(A, p)
    % quantiles along dimension 2 for each row of A (T x M) -> T x numel(p)
    Q = zeros(size(A,1), numel(p));
    for i = 1:size(A,1)
        Q(i,:) = quantSorted(sort(A(i,:)), p);
    end
end

function m2 = gaussNegSecondMoment(mu, s)
    % E[v^2 1{v<0}] for v ~ N(mu, s^2):  (mu^2 + s^2) Phi(-c) - mu s phi(c),  c = mu/s
    if s == 0
        m2 = (mu < 0)*mu^2;  return
    end
    c = mu/s;
    Phi = 0.5*erfc(c/sqrt(2));
    phi = exp(-c^2/2)/sqrt(2*pi);
    m2 = (mu^2 + s^2)*Phi - mu*s*phi;
end