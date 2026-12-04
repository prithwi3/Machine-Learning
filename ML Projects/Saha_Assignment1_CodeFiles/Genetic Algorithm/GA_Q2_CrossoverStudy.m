%% GA Q2 - Crossover Comparison

clear;
clc;

%% Parameters

MaxIter = 400;
NumPop = 200;

pcrossover = 0.9;
pmutation = 0.6;

Nruns = 25;

Methods = {'Arithmetic','Heuristic','New'};


%% Storage

% Columns:
% 1 = Mean Objective
% 2 = SD Objective
% 3 = Mean Runtime
% 4 = SD Runtime

Results = zeros(length(Methods),4);


%% Run Experiments

for m = 1:length(Methods)

    ObjValues = zeros(Nruns,1);
    RunTimes = zeros(Nruns,1);

    fprintf('\n========================================\n');
    fprintf('Running %s Crossover\n', Methods{m});
    fprintf('========================================\n');

    for run = 1:Nruns

        [~, BestObj, RunTime, ~] = ...
            GA_Run_Q2(...
            MaxIter,...
            NumPop,...
            pcrossover,...
            pmutation,...
            Methods{m});

        ObjValues(run) = BestObj;
        RunTimes(run) = RunTime;

        fprintf('Run %d/%d\n', run, Nruns);

    end


    %% Calculate Results

    Results(m,1) = mean(ObjValues);
    Results(m,2) = std(ObjValues);

    Results(m,3) = mean(RunTimes);
    Results(m,4) = std(RunTimes);

end


%% Display Results

fprintf('\n\n');
fprintf('========================================\n');
fprintf('Q2 Crossover Comparison Results\n');
fprintf('========================================\n');

fprintf('\n');
fprintf('Method\t\tMean Obj\t\tSD Obj\t\tMean Time\tSD Time\n');

for m = 1:length(Methods)

    fprintf('%s\t\t%.10f\t%.10f\t%.6f\t%.6f\n', ...
        Methods{m}, ...
        Results(m,1), ...
        Results(m,2), ...
        Results(m,3), ...
        Results(m,4));

end


%% Save Results

save('GA_Q2_Crossover_Results.mat','Results','Methods');

fprintf('\nResults saved to GA_Q2_Crossover_Results.mat\n');