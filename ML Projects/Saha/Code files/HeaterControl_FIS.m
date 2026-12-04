%% MECE 694 - Assignment 4, Question 1: Fuzzy Inference for Temperature Control
% Mamdani fuzzy inference system for a room heater.
%   Inputs : TE  = T_desired - T_current        [degC]      range -10 .. 10
%            RTC = dT_current/dt                 [degC/min]  range  -5 .. 5
%   Output : HC  = heater power                  [%]         range   0 .. 100
% Sign convention: TE > 0  -> room is colder than set point -> heat more
%                  RTC > 0 -> room is warming up            -> heat less
% Requires: Fuzzy Logic Toolbox (R2018b or newer)
clear; clc; close all;

%% (1) Create the Mamdani FIS
fis = mamfis('Name', 'HeaterControl');
fis.AndMethod             = 'min';
fis.OrMethod              = 'max';
fis.ImplicationMethod     = 'min';
fis.AggregationMethod     = 'max';
fis.DefuzzificationMethod = 'centroid';

% ---- Input 1: Temperature Error (5 MFs) ---------------------------------
fis = addInput(fis, [-10 10], 'Name', 'TE');
fis = addMF(fis, 'TE', 'trapmf', [-10 -10 -6 -3], 'Name', 'NB');   % much too hot
fis = addMF(fis, 'TE', 'trimf',  [ -6  -3  0],    'Name', 'NS');   % a bit too hot
fis = addMF(fis, 'TE', 'trimf',  [ -2   0  2],    'Name', 'ZE');   % at set point
fis = addMF(fis, 'TE', 'trimf',  [  0   3  6],    'Name', 'PS');   % a bit too cold
fis = addMF(fis, 'TE', 'trapmf', [  3   6 10 10], 'Name', 'PB');   % much too cold

% ---- Input 2: Rate of Temperature Change (3 MFs) ------------------------
fis = addInput(fis, [-5 5], 'Name', 'RTC');
fis = addMF(fis, 'RTC', 'trapmf', [-5 -5 -2 0],   'Name', 'Falling');
fis = addMF(fis, 'RTC', 'trimf',  [-1.5 0 1.5],   'Name', 'Steady');
fis = addMF(fis, 'RTC', 'trapmf', [0 2 5 5],      'Name', 'Rising');

% ---- Output: Heater Control (5 MFs) -------------------------------------
fis = addOutput(fis, [0 100], 'Name', 'HC');
fis = addMF(fis, 'HC', 'trimf', [  0   0  25], 'Name', 'Off');
fis = addMF(fis, 'HC', 'trimf', [  0  25  50], 'Name', 'Low');
fis = addMF(fis, 'HC', 'trimf', [ 25  50  75], 'Name', 'Medium');
fis = addMF(fis, 'HC', 'trimf', [ 50  75 100], 'Name', 'High');
fis = addMF(fis, 'HC', 'trimf', [ 75 100 100], 'Name', 'Full');

%% (2) Rule base (5 x 3 = 15 rules)
%            RTC:  Falling  Steady  Rising
% TE = NB          Off      Off     Off
% TE = NS          Low      Off     Off
% TE = ZE          High     Medium  Low
% TE = PS          Full     High    Medium
% TE = PB          Full     Full    High
% Rule matrix columns: [TE_MF  RTC_MF  HC_MF  weight  connection(1=AND)]
OutTable = [1 1 1;
            2 1 1;
            4 3 2;
            5 4 3;
            5 5 4];
ruleList = zeros(15, 5);
r = 0;
for i = 1:5            % TE MF index
    for j = 1:3        % RTC MF index
        r = r + 1;
        ruleList(r,:) = [i j OutTable(i,j) 1 1];
    end
end
fis = addRule(fis, ruleList);

% Save the FIS (open it with fuzzyLogicDesigner('HeaterControl.fis') for screenshots)
writeFIS(fis, 'HeaterControl');
disp(showrule(fis))

%% (3) Architecture plots for the report
figure('Name','FIS architecture');      plotfis(fis);
figure('Name','Membership functions', 'Position', [100 100 1200 350]);
subplot(1,3,1); plotmf(fis, 'input', 1);  title('Temperature Error (TE)');   xlabel('TE [^oC]')
subplot(1,3,2); plotmf(fis, 'input', 2);  title('Rate of Change (RTC)');     xlabel('RTC [^oC/min]')
subplot(1,3,3); plotmf(fis, 'output', 1); title('Heater Control (HC)');      xlabel('HC [%]')
figure('Name','Control surface');
gensurf(fis); title('Control surface HC(TE, RTC)'); view(-130, 30)
% Rule viewer (take a screenshot for the report):
% ruleview(fis)

%% (4) Scenario testing
Scenario = ["Very cold, still cooling"; "Very cold, steady"; "Very cold, warming fast";
            "Slightly cold, cooling";   "Slightly cold, steady"; "Slightly cold, warming";
            "At set point, cooling";    "At set point, steady";  "At set point, warming";
            "Slightly hot, cooling";    "Slightly hot, steady";  "Very hot, steady";
            "Very hot, warming"];
TE  = [ 8;  8;  8;  3;  3;  3;  0;  0;  0; -3; -3; -8; -8];
RTC = [-2;  0;  3; -1;  0;  1; -1;  0;  1; -1;  0;  0;  2];
HC  = evalfis(fis, [TE RTC]);
Results = table(Scenario, TE, RTC, round(HC,1), 'VariableNames', ...
                {'Scenario','TE_degC','RTC_degC_per_min','HC_percent'});
disp(Results)
writetable(Results, 'Q1_Scenarios.csv');

% HC vs TE for three RTC values (shows the monotonic behaviour)
te = linspace(-10, 10, 201)';
figure('Name','HC vs TE');  hold on
for rtc = [-2 0 2]
    plot(te, evalfis(fis, [te, rtc*ones(size(te))]), 'LineWidth', 1.5, ...
         'DisplayName', sprintf('RTC = %g ^oC/min', rtc));
end
hold off; grid on; legend('Location','northwest');
xlabel('TE [^oC]'); ylabel('HC [%]'); title('Heater output vs. temperature error')

%% (5) Closed-loop check with a simple room model (Edmonton winter)
% dT/dt = a*HC/100 - b*(T - T_out)     [degC/min],  a = 1.0, b = 0.01, T_out = -20 degC
% Start at 15 degC, set point 21 degC, step to 18 degC at t = 150 min
S = simulateRoom(fis);
figure('Name','Closed-loop simulation');
subplot(2,1,1); plot(S.t, S.T, 'LineWidth', 1.5); hold on; plot(S.t, S.Tset, '--k'); hold off
grid on; ylabel('Room temperature T [^oC]'); legend('Room','Set point','Location','southeast')
title('Closed-loop response, outdoor temperature -20 ^oC')
subplot(2,1,2); plot(S.t, S.u, 'LineWidth', 1.5); grid on
xlabel('Time t [min]'); ylabel('HC [%]')
fprintf('Steady-state error (21 degC): %.2f | (18 degC): %.2f | overshoot %.2f degC | rise time %.1f min\n', ...
        S.ess21, S.ess18, S.overshoot, S.rise);

%% (6) Parameter study: defuzzification method and width of the ZE set
Variant = strings(0); Ess21 = []; Ess18 = []; Overshoot = []; Rise = []; HC_min = [];
for m = ["centroid" "bisector" "mom"]
    f = fis;  f.DefuzzificationMethod = char(m);
    S = simulateRoom(f);
    Variant(end+1) = "Defuzz = " + m + ", ZE = [-2 0 2]"; %#ok<SAGROW>
    Ess21(end+1) = S.ess21; Ess18(end+1) = S.ess18; Overshoot(end+1) = S.overshoot; %#ok<SAGROW>
    Rise(end+1) = S.rise; HC_min(end+1) = evalfis(f, [-8 0]); %#ok<SAGROW>
end
for w = [1 3]
    f = fis;  f.Inputs(1).MembershipFunctions(3).Parameters = [-w 0 w];
    S = simulateRoom(f);
    Variant(end+1) = sprintf("Defuzz = centroid, ZE = [-%d 0 %d]", w, w); %#ok<SAGROW>
    Ess21(end+1) = S.ess21; Ess18(end+1) = S.ess18; Overshoot(end+1) = S.overshoot; %#ok<SAGROW>
    Rise(end+1) = S.rise; HC_min(end+1) = evalfis(f, [-8 0]); %#ok<SAGROW>
end
Sensitivity = table(Variant', Ess21', Ess18', Overshoot', Rise', HC_min', 'VariableNames', ...
    {'Variant','Ess_21C','Ess_18C','Overshoot_C','RiseTime_min','HC_min_pct'});
disp(Sensitivity); writetable(Sensitivity, 'Q1_Sensitivity.csv');

%% Local function
function S = simulateRoom(fis)
    a = 1.0;  b = 0.01;  T_out = -20;  dt = 0.1;
    t = 0:dt:300;
    Tset = 21*ones(size(t));  Tset(t >= 150) = 18;
    T = zeros(size(t));  T(1) = 15;  u = zeros(size(t));  dTdt = 0;
    for k = 1:numel(t)
        te_k  = max(min(Tset(k) - T(k), 10), -10);
        rtc_k = max(min(dTdt, 5), -5);
        u(k)  = evalfis(fis, [te_k rtc_k]);
        dTdt  = a*u(k)/100 - b*(T(k) - T_out);
        if k < numel(t), T(k+1) = T(k) + dt*dTdt; end
    end
    [~, k145] = min(abs(t - 145));
    S.t = t; S.T = T; S.u = u; S.Tset = Tset;
    S.ess21     = Tset(k145) - T(k145);              % e_ss = T_set - T  (negative = room too warm)
    S.ess18     = Tset(end) - T(end);
    S.overshoot = max(T(t < 150)) - 21;
    S.rise      = t(find(T >= 15 + 0.9*6, 1));       % time to 90% of the 6 degC step
end
