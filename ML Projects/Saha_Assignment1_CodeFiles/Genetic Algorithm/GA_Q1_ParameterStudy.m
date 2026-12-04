%% Genetic Algorithm - Question 1
% Function 2 - Drop-Wave

clc
clear
close all


%% Number of Independent Runs

Nruns = 25;


%% Default Parameters

MaxIter = 200;

NumPop = 50;

pcrossover = 0.6;

pmutation = 0.4;

SelectionMethod = 'RWS';


%% =========================================================
% 1. Maximum Number of Iterations
% ==========================================================

MaxIterValues = [50 100 200 400];

Results_MaxIter = zeros(length(MaxIterValues),4);


for k = 1:length(MaxIterValues)

    Obj = zeros(Nruns,1);

    Time = zeros(Nruns,1);


    for r = 1:Nruns

        [~,Obj(r),Time(r)] = GA_Run(...
            MaxIterValues(k),...
            NumPop,...
            pcrossover,...
            pmutation,...
            SelectionMethod);

    end


    Results_MaxIter(k,1) = mean(Obj);

    Results_MaxIter(k,2) = std(Obj);

    Results_MaxIter(k,3) = mean(Time);

    Results_MaxIter(k,4) = std(Time);

end


disp('Maximum Iterations')

disp('Mean Obj | SD Obj | Mean Time | SD Time')

disp(Results_MaxIter)



%% =========================================================
% 2. Population Size
% ==========================================================

NumPopValues = [10 25 50 100 200];

Results_NumPop = zeros(length(NumPopValues),4);


for k = 1:length(NumPopValues)

    Obj = zeros(Nruns,1);

    Time = zeros(Nruns,1);


    for r = 1:Nruns

        [~,Obj(r),Time(r)] = GA_Run(...
            MaxIter,...
            NumPopValues(k),...
            pcrossover,...
            pmutation,...
            SelectionMethod);

    end


    Results_NumPop(k,1) = mean(Obj);

    Results_NumPop(k,2) = std(Obj);

    Results_NumPop(k,3) = mean(Time);

    Results_NumPop(k,4) = std(Time);

end


disp('Population Size')

disp('Mean Obj | SD Obj | Mean Time | SD Time')

disp(Results_NumPop)



%% =========================================================
% 3. Crossover Percentage
% ==========================================================

pcValues = [0.3 0.6 0.9];

Results_pc = zeros(length(pcValues),4);


for k = 1:length(pcValues)

    Obj = zeros(Nruns,1);

    Time = zeros(Nruns,1);


    for r = 1:Nruns

        [~,Obj(r),Time(r)] = GA_Run(...
            MaxIter,...
            NumPop,...
            pcValues(k),...
            pmutation,...
            SelectionMethod);

    end


    Results_pc(k,1) = mean(Obj);

    Results_pc(k,2) = std(Obj);

    Results_pc(k,3) = mean(Time);

    Results_pc(k,4) = std(Time);

end


disp('Crossover Percentage')

disp('Mean Obj | SD Obj | Mean Time | SD Time')

disp(Results_pc)



%% =========================================================
% 4. Mutation Percentage
% ==========================================================

pmValues = [0.2 0.4 0.6];

Results_pm = zeros(length(pmValues),4);


for k = 1:length(pmValues)

    Obj = zeros(Nruns,1);

    Time = zeros(Nruns,1);


    for r = 1:Nruns

        [~,Obj(r),Time(r)] = GA_Run(...
            MaxIter,...
            NumPop,...
            pcrossover,...
            pmValues(k),...
            SelectionMethod);

    end


    Results_pm(k,1) = mean(Obj);

    Results_pm(k,2) = std(Obj);

    Results_pm(k,3) = mean(Time);

    Results_pm(k,4) = std(Time);

end


disp('Mutation Percentage')

disp('Mean Obj | SD Obj | Mean Time | SD Time')

disp(Results_pm)



%% =========================================================
% Save Results
% ==========================================================

save GA_Q1_Results.mat

disp('Results saved as GA_Q1_Results.mat')