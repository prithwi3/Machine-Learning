%% QUESTION 2 — MLP PERFORMANCE COMPARISON
% Compares:
% 1. Custom MLP with Sigmoid activation
% 2. MATLAB MLP with trainlm
% 3. MATLAB MLP with trainbr
% 4. MATLAB MLP with trainscg
%
% Hidden neurons: 2, 5, 10, 15, 20
% Each case is repeated 10 times.
% Final result = Mean Accuracy +/- Standard Deviation

clear;
clc;
close all;

fprintf('\n===============================================\n');
fprintf('       QUESTION 2 — MLP COMPARISON\n');
fprintf('===============================================\n');

%% SETTINGS

HiddenSizes = [2 5 10 15 20];
NumRuns = 10;

NumHiddenCases = length(HiddenSizes);

CustomAccuracy = zeros(NumRuns,NumHiddenCases);
TrainLMAccuracy = zeros(NumRuns,NumHiddenCases);
TrainBRAccuracy = zeros(NumRuns,NumHiddenCases);
TrainSCGAccuracy = zeros(NumRuns,NumHiddenCases);

% Fixed seed makes the whole experiment reproducible
rng(1);

%% OPTIMIZATION SETTINGS FOR CUSTOM MLP

options = optimoptions('fminunc', ...
    'Algorithm','quasi-newton', ...
    'SpecifyObjectiveGradient',true, ...
    'Display','off', ...
    'MaxIterations',150, ...
    'OptimalityTolerance',1e-6);

lambda = 0;

%% LOOP THROUGH HIDDEN-LAYER SIZES

for h = 1:NumHiddenCases

    hiddenLayerSize = HiddenSizes(h);

    fprintf('\n===============================================\n');
    fprintf('Hidden Layer Size = %d\n',hiddenLayerSize);
    fprintf('===============================================\n');

    %% REPEAT 10 TIMES

    for run = 1:NumRuns

        fprintf('Run %d/%d ... ',run,NumRuns);

        %% -------------------------------------------------------------
        % 1. CREATE RANDOM TWO-CLASS DATASET
        %% -------------------------------------------------------------

        Mu1 = [5 5];
        Sigma1 = [3 0.1; 0.1 3];

        X1 = mvnrnd(Mu1,Sigma1,50)';

        Mu1b = [6 -2];
        Sigma1b = [2 0; 0 2];

        X1 = [X1 mvnrnd(Mu1b,Sigma1b,50)'];

        Mu2 = [1 1];
        Sigma2 = [5 0.5; 0.5 5];

        X2 = mvnrnd(Mu2,Sigma2,100)';

        x = [X1 X2];

        t_org = [ones(1,size(X1,2)), ...
            -1*ones(1,size(X2,2))];

        %% -------------------------------------------------------------
        % 2. CONVERT TARGETS TO TWO-OUTPUT FORMAT
        %% -------------------------------------------------------------

        t = [t_org; t_org];

        t(1,t(1,:) == -1) = 0;

        t(2,t(2,:) == 1) = 0;
        t(2,t(2,:) == -1) = 1;

        NumFeatures = size(x,1);
        NumClasses = 2;

        %% =============================================================
        % METHOD 1 — CUSTOM MLP
        %% =============================================================

        Initial_theta1 = RandomInitialWeights_Incomplete( ...
            NumFeatures,hiddenLayerSize);

        Initial_theta2 = RandomInitialWeights_Incomplete( ...
            hiddenLayerSize,NumClasses);

        ANN_Initial_Weights = ...
            [Initial_theta1(:); Initial_theta2(:)];

        Objective = @(ANN_Weights) ...
            MyANNObjecFunction_Incomplete( ...
            ANN_Weights, ...
            NumFeatures, ...
            hiddenLayerSize, ...
            NumClasses, ...
            x,t,lambda);

        ANN_Weights = fminunc( ...
            Objective, ...
            ANN_Initial_Weights, ...
            options);

        theta1 = reshape( ...
            ANN_Weights(1:hiddenLayerSize*(NumFeatures+1)), ...
            hiddenLayerSize, ...
            NumFeatures+1);

        theta2 = reshape( ...
            ANN_Weights( ...
            1+hiddenLayerSize*(NumFeatures+1):end), ...
            NumClasses, ...
            hiddenLayerSize+1);

        yCustom = PredictMLPOutputs(theta1,theta2,x);

        [~,PredictedCustom] = max(yCustom,[],1);
        [~,ActualClass] = max(t,[],1);

        CustomAccuracy(run,h) = ...
            mean(PredictedCustom == ActualClass)*100;

        %% =============================================================
        % METHOD 2 — MATLAB MLP WITH TRAINLM
        %% =============================================================

        netLM = patternnet(hiddenLayerSize,'trainlm');

        % Use all observations for training
        netLM.divideFcn = 'dividetrain';

        % Sigmoid hidden layer
        netLM.layers{1}.transferFcn = 'logsig';

        % Suppress graphical training window
        netLM.trainParam.showWindow = false;
        netLM.trainParam.showCommandLine = false;

        netLM = train(netLM,x,t);

        yLM = netLM(x);

        [~,PredictedLM] = max(yLM,[],1);

        TrainLMAccuracy(run,h) = ...
            mean(PredictedLM == ActualClass)*100;

        %% =============================================================
        % METHOD 3 — MATLAB MLP WITH TRAINBR
        %% =============================================================

        netBR = patternnet(hiddenLayerSize,'trainbr');

        netBR.divideFcn = 'dividetrain';

        netBR.layers{1}.transferFcn = 'logsig';

        netBR.trainParam.showWindow = false;
        netBR.trainParam.showCommandLine = false;

        netBR = train(netBR,x,t);

        yBR = netBR(x);

        [~,PredictedBR] = max(yBR,[],1);

        TrainBRAccuracy(run,h) = ...
            mean(PredictedBR == ActualClass)*100;

        %% =============================================================
        % METHOD 4 — MATLAB MLP WITH TRAINSCG
        %% =============================================================

        netSCG = patternnet(hiddenLayerSize,'trainscg');

        netSCG.divideFcn = 'dividetrain';

        netSCG.layers{1}.transferFcn = 'logsig';

        netSCG.trainParam.showWindow = false;
        netSCG.trainParam.showCommandLine = false;

        netSCG = train(netSCG,x,t);

        ySCG = netSCG(x);

        [~,PredictedSCG] = max(ySCG,[],1);

        TrainSCGAccuracy(run,h) = ...
            mean(PredictedSCG == ActualClass)*100;

        %% SHOW CURRENT RUN RESULTS

        fprintf(['Custom %.2f%% | trainlm %.2f%% | ', ...
            'trainbr %.2f%% | trainscg %.2f%%\n'], ...
            CustomAccuracy(run,h), ...
            TrainLMAccuracy(run,h), ...
            TrainBRAccuracy(run,h), ...
            TrainSCGAccuracy(run,h));

    end

end

%% =============================================================
% CALCULATE MEAN ACCURACY
%% =============================================================

CustomMean = mean(CustomAccuracy,1);
LMMean = mean(TrainLMAccuracy,1);
BRMean = mean(TrainBRAccuracy,1);
SCGMean = mean(TrainSCGAccuracy,1);

%% =============================================================
% CALCULATE STANDARD DEVIATION
%% =============================================================

CustomSTD = std(CustomAccuracy,0,1);
LMSTD = std(TrainLMAccuracy,0,1);
BRSTD = std(TrainBRAccuracy,0,1);
SCGSTD = std(TrainSCGAccuracy,0,1);

%% =============================================================
% DISPLAY FINAL RESULTS
%% =============================================================

fprintf('\n\n');
fprintf('===============================================================\n');
fprintf('                QUESTION 2 FINAL RESULTS\n');
fprintf('===============================================================\n');

fprintf('\nHidden neurons:');

for h = 1:NumHiddenCases
    fprintf('%12d',HiddenSizes(h));
end

fprintf('\n');

fprintf('\nCUSTOM MLP:\n');

for h = 1:NumHiddenCases
    fprintf('%d neurons: %.2f +/- %.2f %%\n', ...
        HiddenSizes(h),CustomMean(h),CustomSTD(h));
end

fprintf('\nMATLAB trainlm:\n');

for h = 1:NumHiddenCases
    fprintf('%d neurons: %.2f +/- %.2f %%\n', ...
        HiddenSizes(h),LMMean(h),LMSTD(h));
end

fprintf('\nMATLAB trainbr:\n');

for h = 1:NumHiddenCases
    fprintf('%d neurons: %.2f +/- %.2f %%\n', ...
        HiddenSizes(h),BRMean(h),BRSTD(h));
end

fprintf('\nMATLAB trainscg:\n');

for h = 1:NumHiddenCases
    fprintf('%d neurons: %.2f +/- %.2f %%\n', ...
        HiddenSizes(h),SCGMean(h),SCGSTD(h));
end

%% =============================================================
% CREATE SUMMARY TABLE
%% =============================================================

ResultsTable = table( ...
    HiddenSizes', ...
    CustomMean',CustomSTD', ...
    LMMean',LMSTD', ...
    BRMean',BRSTD', ...
    SCGMean',SCGSTD', ...
    'VariableNames', { ...
    'Hidden_Neurons', ...
    'Custom_Mean','Custom_STD', ...
    'TrainLM_Mean','TrainLM_STD', ...
    'TrainBR_Mean','TrainBR_STD', ...
    'TrainSCG_Mean','TrainSCG_STD'});

fprintf('\n===============================================\n');
fprintf('SUMMARY TABLE\n');
fprintf('===============================================\n');

disp(ResultsTable);

%% =============================================================
% SAVE ALL QUESTION 2 RESULTS
%% =============================================================

save('Question2_MLP_Results.mat', ...
    'HiddenSizes', ...
    'CustomAccuracy', ...
    'TrainLMAccuracy', ...
    'TrainBRAccuracy', ...
    'TrainSCGAccuracy', ...
    'CustomMean','CustomSTD', ...
    'LMMean','LMSTD', ...
    'BRMean','BRSTD', ...
    'SCGMean','SCGSTD', ...
    'ResultsTable');

writetable(ResultsTable,'Question2_MLP_Results.xlsx');

fprintf('\nResults saved as:\n');
fprintf('Question2_MLP_Results.mat\n');
fprintf('Question2_MLP_Results.xlsx\n');

fprintf('\n===============================================\n');
fprintf('          QUESTION 2 COMPUTATION DONE\n');
fprintf('===============================================\n');