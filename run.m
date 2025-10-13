warning off;
clear;
addpath(genpath('./'));
%DBDIR = 'D:/data/';
DBDIR = './dataset/';
i = 1;
DataName{i} = 'COIL20'; i = i + 1;
dbNum = length(DataName);
for dsi = 1:dbNum

    clear X gt Y;
    dataName = DataName{dsi};   
    dbfilename = sprintf('%s%s.mat',DBDIR,dataName);
    load(dbfilename);

    Y = gt;    
    k = length(unique(Y));
    V = length(X);
    numview = V;
    n = length(Y);
    for v = 1:numview
        X{v} = X{v}';
        X{v}=mapstd (X{v},0 ,1); 
    end

    beta_list = [0.1 1 10 100 1000, 10000];   
    m_list = [1 2 4 5 10] * k;
    lambda_list = [0.0001, 0.001 0.01 0.1 1]; 
 
    rng(2025,'twister');
    for i_m = 1:length(m_list)
        m = m_list(i_m);      
        tic;
        anchors = cell(V, 1);
        for v = 1:numview
            anchors{v} = kmeans_centers(X{v}, m, 0);
        end
        str1 = sprintf('construct anchors cost: %.4f sec\n', toc);
        %fprintf('%s %s', dataName, str1);
        for i_beta = 1:length(beta_list)
            for i_lambda = 1:length(lambda_list)  
                beta = beta_list(i_beta);
                lambda = lambda_list(i_lambda);      
                tic;
                [y_pred] = TCAA(m, beta, lambda, Y, X, anchors);
                res = Clustering8Measure(Y, y_pred);
                str = sprintf('db:%s n:%d | ACC:%.4f nmi:%.4f AR:%.4f Fscore:%.4f Purity:%.4f Precision:%.4f Recall:%.4f | para: V=%d,clu=%d, m=%d,  beta=%.4f,lambda=%.5f,  run:%.2fs %s %s\n',...
                    dataName, n, res(1), res(2), res(3), res(4), res(5), res(6), res(7), ...
                     V, k, m,  beta, lambda, toc, str1, GetTimeStrForLog());
                fprintf('%s', str);
            end
        end
        clear anchors;
    end
    clear X Y k;   
end
   