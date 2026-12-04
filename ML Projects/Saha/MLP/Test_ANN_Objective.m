
%% STEP 3: TRAIN CUSTOM MLP USING FMINUNC

clear;
clc;
close all;

%% 1. CREATE DATA

Mu1 = [5 5];
Sigma1 = [3 0.1; 0.1 3];
X1 = mvnrnd(Mu1, Sigma1, 50)';

Mu1 = [6 -2];
Sigma1 = [2 0; 0 2];
X1 = [X1 mvnrnd(Mu1, Sigma1, 50)'];

Mu2 = [1 1];
Sigma2 = [5 0.5; 0.5 5];
X2 = mvnrnd(Mu2, Sigma2, 100)';

x = [X1'; X2']';

t_org = [ones(size(X1,2),1); ...
    -1*ones(size(X2,2),1)]';

figure(1);
plot(X1(1,:),X1(2,:),'b*');
hold on;
plot(X2(1,:),X2(2,:),'r+');
hold off;
xlabel('x_1');
ylabel('x_2');
legend('Class 1','Class 2');
title('Original Classification Data');

%% 2. PREPARE TARGET OUTPUTS

t = [t_org; t_org];
t(1,t(1,:) == -1) = 0;
t(2,t(2,:) == 1) = 0;
t(2,t(2,:) == -1) = 1;

%% 3. INITIALIZE MLP PARAMETERS

NumFeatures = size(x,1);
hiddenLayerSize = 10;
NumClasses = 2;

Initial_theta1 = RandomInitialWeights_Incomplete( ...
    NumFeatures,hiddenLayerSize);

Initial_theta2 = RandomInitialWeights_Incomplete( ...
    hiddenLayerSize,NumClasses);

ANN_Initial_Weights = [Initial_theta1(:); Initial_theta2(:)];

lambda = 0;

%% 4. DEFINE OBJECTIVE FUNCTION

Objective = @(ANN_Weights) MyANNObjecFunction_Incomplete( ...
    ANN_Weights,NumFeatures,hiddenLayerSize, ...
    NumClasses,x,t,lambda);

%% 5. TRAIN USING FMINUNC

options = optimoptions('fminunc', ...
    'Algorithm','quasi-newton', ...
    'SpecifyObjectiveGradient',true, ...
    'Display','iter', ...
    'MaxIterations',150, ...
    'OptimalityTolerance',1e-6);

fprintf('\n===== CUSTOM MLP TRAINING STARTED =====\n');

[ANN_Weights,FinalCost,ExitFlag,Output] = ...
    fminunc(Objective,ANN_Initial_Weights,options);

fprintf('\n===== TRAINING COMPLETED =====\n');
fprintf('Initial Cost: %.8f\n', ...
    Objective(ANN_Initial_Weights));
fprintf('Final Cost: %.8f\n',FinalCost);
fprintf('Exit Flag: %d\n',ExitFlag);
fprintf('Iterations: %d\n',Output.iterations);

%% 6. EXTRACT OPTIMIZED WEIGHTS

theta1 = reshape(ANN_Weights(1:hiddenLayerSize*(NumFeatures+1)), ...
    hiddenLayerSize,NumFeatures+1);

theta2 = reshape(ANN_Weights(1+hiddenLayerSize*(NumFeatures+1):end), ...
    NumClasses,hiddenLayerSize+1);

%% 7. PREDICT OUTPUTS

y = PredictMLPOutputs(theta1,theta2,x);

%% 8. GENERATE CONFUSION MATRIX

figure;
plotconfusion(t,y,'All Data');
title('Performance of Custom MLP Implementation');

%% 9. CALCULATE CLASSIFICATION ACCURACY

[~,PredictedClass] = max(y,[],1);
[~,ActualClass] = max(t,[],1);

Accuracy = mean(PredictedClass == ActualClass)*100;

fprintf('\n===== CLASSIFICATION RESULTS =====\n');
fprintf('Classification Accuracy: %.2f%%\n',Accuracy);
fprintf('Total Observations: %d\n',size(x,2));
fprintf('Correct Predictions: %d\n', ...
    sum(PredictedClass == ActualClass));
fprintf('Incorrect Predictions: %d\n', ...
    sum(PredictedClass ~= ActualClass));

%% 10. SAVE RESULTS

save('ANN_Training_Results.mat', ...
    'ANN_Weights','theta1','theta2','FinalCost', ...
    'ExitFlag','Output','Accuracy','y','t','x');

fprintf('\nResults saved to ANN_Training_Results.mat\n');
fprintf('===== STEP 3 COMPLETED =====\n');
