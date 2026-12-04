%% =========================================================
% QUESTION 3 - CLASSIFICATION USING KERNEL SVM
%
% Section 1: Create the two-class classification problem
% Section 2: MATLAB KSVM (fitcsvm) and its confusion matrix
% Section 3: Custom KSVM, decision boundary and confusion matrix
%
% REQUIRED FILES (same folder):
%   KernelFunction_Incomplete.m
%   MySumFunc.m
%   KSVM_Question3_Results.mat   (optional: the saved problem that
%                                 was used for the report results)
%% =========================================================

clear;
clc;
close all;

fprintf('\n=====================================================\n');
fprintf('       QUESTION 3 - KERNEL SVM\n');
fprintf('=====================================================\n');


%% =========================================================
% SETTINGS
%% =========================================================

% Penalty coefficients
C_Custom = 10;
C_MATLAB = 2;

AlphaTolerance = 1e-6;

% Kernel of the custom KSVM: 'Gaussian', 'Logistic' or 'HypTan'
KernelType = 'Gaussian';
KernelParameter = 1.5;      % sigma for Gaussian

% true  -> use the saved problem so that the report numbers reproduce
% false -> create a new random problem
UseSavedProblem = true;
SavedFile = 'KSVM_Question3_Results.mat';

% true -> save large PNG files of the figures for the report
ExportFigures = true;


%% =========================================================
% SECTION 1 - CREATE THE CLASSIFICATION PROBLEM
%% =========================================================

if UseSavedProblem && exist(SavedFile,'file') == 2

    SavedData = load(SavedFile);

    x = double(SavedData.x);

    % Class labels: 1 for Class 1 and -1 for Class 2
    t_org = double(SavedData.t(:)');

    fprintf('\nThe saved Question 3 problem was loaded.\n');

else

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

    t_org = [ones(1,size(X1,2)) -ones(1,size(X2,2))];

    fprintf('\nA new random problem was created.\n');

end

figure(1);
plot(x(1,t_org == 1),x(2,t_org == 1),'b*');
hold on;
plot(x(1,t_org == -1),x(2,t_org == -1),'r+');
hold off;
xlabel('x_1');
ylabel('x_2');
legend('Class 1','Class 2');
title('Original Classification Data');
grid on;

% plotconfusion needs two rows: [Class 1; Class 2] with 0/1 entries
ToTargetFormat = @(labels) double([labels == 1; labels == -1]);


%% =========================================================
% SECTION 2 - MATLAB KSVM
%% =========================================================

fprintf('\n=====================================================\n');
fprintf('SECTION 2 - MATLAB KSVM (Gaussian)\n');
fprintf('=====================================================\n');

SVM_MATLAB = fitcsvm( ...
    x', ...
    t_org', ...
    'BoxConstraint',C_MATLAB, ...
    'KernelFunction','gaussian', ...
    'CrossVal','off', ...
    'Solver','ISDA');

Prediction_MATLAB = predict(SVM_MATLAB,x')';

Accuracy_MATLAB = mean(Prediction_MATLAB == t_org)*100;

fprintf('MATLAB KSVM accuracy: %.2f%%\n',Accuracy_MATLAB);

figure;
plotconfusion( ...
    ToTargetFormat(t_org), ...
    ToTargetFormat(Prediction_MATLAB), ...
    'MATLAB KSVM');
title('Confusion Matrix: MATLAB Gaussian KSVM');
FigureMATLABConfusion = gcf;


%% =========================================================
% SECTION 3 - CUSTOM KSVM
%% =========================================================

fprintf('\n=====================================================\n');
fprintf('SECTION 3 - CUSTOM KSVM (%s kernel)\n',KernelType);
fprintf('=====================================================\n');

Result = TrainCustomKSVM( ...
    x, ...
    t_org, ...
    KernelType, ...
    KernelParameter, ...
    C_Custom, ...
    AlphaTolerance);

fprintf('quadprog exit flag:       %d\n',Result.ExitFlag);
fprintf('Diagonal shift (PSD):     %.4g\n',Result.PSDShift);
fprintf('Number of support vectors: %d\n',length(Result.S));
fprintf('Number of margin SVs:      %d\n',length(Result.MarginSV));
fprintf('Bias theta0:               %.4f\n',Result.theta0);
fprintf('Custom KSVM accuracy:      %.2f%%\n',Result.Accuracy);

figure;
plotconfusion( ...
    ToTargetFormat(t_org), ...
    ToTargetFormat(Result.Prediction), ...
    'Custom KSVM');
title('Confusion Matrix: Custom Gaussian KSVM');
FigureCustomConfusion = gcf;

FigureBoundary = PlotKSVMBoundary( ...
    x, ...
    t_org, ...
    Result, ...
    sprintf('%s Kernel, parameter = %.4g, C = %g', ...
    KernelType,KernelParameter(1),C_Custom));


%% =========================================================
% COMPARISON
%% =========================================================

fprintf('\n=====================================================\n');
fprintf('COMPARISON\n');
fprintf('=====================================================\n');

fprintf('Custom KSVM : %.2f%%\n',Result.Accuracy);
fprintf('MATLAB KSVM : %.2f%%\n',Accuracy_MATLAB);
fprintf('Difference  : %.2f percentage points\n', ...
    Accuracy_MATLAB - Result.Accuracy);

if UseSavedProblem && exist(SavedFile,'file') == 2

    fprintf(['\nValues stored in the saved file (used in the report):\n', ...
        '  custom %.1f%%, MATLAB %.1f%%, theta0 %.4f, %d support vectors\n'], ...
        SavedData.Custom_Accuracy, ...
        SavedData.MATLAB_Accuracy, ...
        SavedData.theta0, ...
        length(SavedData.S));

end


%% =========================================================
% SAVE FIGURES FOR THE REPORT
%% =========================================================

if ExportFigures

    SaveFigureForReport( ...
        FigureMATLABConfusion, ...
        'q3_matlab_confusion.png', ...
        [800 700], ...
        14);

    SaveFigureForReport( ...
        FigureCustomConfusion, ...
        'q3_custom_confusion.png', ...
        [800 700], ...
        14);

    SaveFigureForReport( ...
        FigureBoundary, ...
        'q3_custom_gaussian_boundary.png', ...
        [1000 750], ...
        14);

    fprintf('\nFigures saved as PNG files in the current folder.\n');

end

fprintf('\n=====================================================\n');
fprintf('QUESTION 3 COMPLETED\n');
fprintf('=====================================================\n');


%% =========================================================
% LOCAL FUNCTION 1 - TRAIN CUSTOM KSVM
%% =========================================================

function Result = TrainCustomKSVM( ...
    x, ...
    t, ...
    KernelType, ...
    KernelParameter, ...
    C, ...
    AlphaTolerance)

% Kernel function handle
Kernel.Type = KernelType;
Kernel.Parameter = KernelParameter;

K = KernelFunction_Incomplete(Kernel);

NumObs = size(x,2);

% Matrix H, with H(i,j) = t(i)*t(j)*K(x(:,i),x(:,j))
H = zeros(NumObs,NumObs);

for i = 1:NumObs
    for j = i:NumObs
        H(i,j) = t(i)*t(j)*K(x(:,i),x(:,j));
        H(j,i) = H(i,j);
    end
end

H = (H + H')/2;

% Numerical stabilization: quadprog needs a positive semidefinite H.
% The Gaussian kernel does not need it (PSDShift = 0).
MinimumEigenvalue = min(real(eig(H)));

if MinimumEigenvalue < -1e-8
    PSDShift = -MinimumEigenvalue + 1e-6;
    H = H + PSDShift*eye(NumObs);
else
    PSDShift = 0;
end

% Quadratic programming problem for the Lagrange multipliers
MinusOnes = -ones(NumObs,1);

Aeq = t;
beq = 0;

lb = zeros(NumObs,1);
ub = C*ones(NumObs,1);

options = optimset( ...
    'Algorithm','interior-point-convex', ...
    'Display','off', ...
    'MaxIter',100);

[alpha_col,~,ExitFlag] = quadprog( ...
    H,MinusOnes,[],[],Aeq,beq,lb,ub,[],options);

if isempty(alpha_col)
    error('quadprog failed for the %s kernel.',KernelType);
end

alpha = alpha_col';
alpha(abs(alpha) < AlphaTolerance) = 0;

% Support vectors
S = find(alpha > AlphaTolerance);

if isempty(S)
    error('No support vectors found for the %s kernel.',KernelType);
end

% Margin support vectors: 0 < alpha < C
MarginSV = find(alpha > AlphaTolerance & alpha < (C - AlphaTolerance));

if isempty(MarginSV)
    MarginSV = S;
end

% Bias term theta0
theta0 = 0;

for i = MarginSV
    theta0 = theta0 + ...
        (t(i) - MySumFunc(x(:,i),alpha(S),t(S),x(:,S),K));
end

theta0 = theta0/length(MarginSV);

% Predictions
DecisionValues = zeros(1,NumObs);
Prediction = zeros(1,NumObs);

for i = 1:NumObs

    DecisionValues(i) = ...
        MySumFunc(x(:,i),alpha(S),t(S),x(:,S),K) + theta0;

    if DecisionValues(i) >= 0
        Prediction(i) = 1;
    else
        Prediction(i) = -1;
    end

end

Result.Accuracy = mean(Prediction == t)*100;
Result.alpha = alpha;
Result.S = S;
Result.MarginSV = MarginSV;
Result.theta0 = theta0;
Result.K = K;
Result.Prediction = Prediction;
Result.DecisionValues = DecisionValues;
Result.ExitFlag = ExitFlag;
Result.PSDShift = PSDShift;

end


%% =========================================================
% LOCAL FUNCTION 2 - PLOT DECISION BOUNDARY
%% =========================================================

function FigureHandle = PlotKSVMBoundary(x,t,Result,PlotTitle)

x1Range = linspace(min(x(1,:))-1,max(x(1,:))+1,150);
x2Range = linspace(min(x(2,:))-1,max(x(2,:))+1,150);

[X1,X2] = meshgrid(x1Range,x2Range);

Z = zeros(size(X1));

S = Result.S;

% Decision function on the grid
for r = 1:size(X1,1)
    for c = 1:size(X1,2)

        CurrentPoint = [X1(r,c); X2(r,c)];

        Z(r,c) = ...
            MySumFunc(CurrentPoint,Result.alpha(S),t(S),x(:,S),Result.K) ...
            + Result.theta0;

    end
end

FigureHandle = figure;

plot(x(1,t == 1),x(2,t == 1),'b*');
hold on;
plot(x(1,t == -1),x(2,t == -1),'r+');
plot(x(1,S),x(2,S),'ko','MarkerSize',7);

% Decision boundary and margins
contour(X1,X2,Z,[0 0],'g','LineWidth',2);
contour(X1,X2,Z,[1 1],'k:','LineWidth',1);
contour(X1,X2,Z,[-1 -1],'k:','LineWidth',1);

hold off;

xlabel('x_1');
ylabel('x_2');

legend('Class 1','Class 2','Support Vectors', ...
    'Decision Boundary','Margin','Location','best');

title(['Custom KSVM - ' PlotTitle]);

grid on;

end


%% =========================================================
% LOCAL FUNCTION 3 - SAVE A FIGURE AS A LARGE PNG
%% =========================================================

function SaveFigureForReport(FigureHandle,FileName,FigureSize,FontSize)

set(FigureHandle,'Position',[100 100 FigureSize(1) FigureSize(2)]);
set(findall(FigureHandle,'-property','FontSize'),'FontSize',FontSize);

drawnow;

print(FigureHandle,FileName,'-dpng','-r300');

end