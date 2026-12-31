function [ws,xs,nexp] = soe(fun,a,b,reps)
%function [ws,xs,nexp] = soe2(fun,a,b)

%
% Step 1: allocate adaptive dyadic nodes and apply least squares 
% to find the weights
%

%
%
% (a). allocate initial soe nodes on (0, infty) with equispaced nodes 
% on each dyadic interval [0,2^(-M)], [2^i,2^(i+1)]
% for i=-M, -M+1, ..., 0, 1, ... N.
%
M=20;
N=32;
%
% ne is the number of nodes on each interval
%
ne = 22;
%
xs = linspace(0,2^(-M),ne);

xs = xs(2:end-1);
for i=-M:N,
    xs = [xs linspace(2^i,2^(i+1),ne)];
    xs = xs(1:end-1);
end
nexp = length(xs);

%
% (b). find interpolation points that will sufficiently resolve the given
% function using chebfun. Can be replaced by adaptive dyadic refinement.
%

if 1 == 2,
    f = chebfun(@(x) fun(x), [a,b], 'splitting', 'on');
    ninterval = length(f.domain)-1
    x = [];

    noversample = 20;
    for i=1:ninterval,
        ncheb = length(f.funs{i});
        A = f.domain(i); B = f.domain(i+1);
        x = [x; chebpts(noversample*ncheb,[A,B])];
        if i < ninterval,
            x = x(1:end-1);
        end
    end

elseif 1 == 2,
    % adaptive refinement towards the left end point a
    mrefine = 30;
    ncheb = 60;

    A = a; B = A + (b-a)*2^(-mrefine);
    x = chebpts(ncheb,[A,B]);
    for i=-mrefine:-1,
        A = B; B = A + (b-a)*2^i;
        x = [x; chebpts(ncheb,[A,B])];
        ncheb = ncheb + 4;
        if i ~= -1,
            x = x(1:end-1);
        end
    end
elseif 1==1,
    % adaptive refinement towards both end points
    npan = 20;
    nsub = 50;
    [sinter,sinterdiff,npanfin]=panelinit(nsub,npan);
    sinter = a+sinter*(b-a);
    x=[];
    npts=101;
    for i=1:npanfin
        A=sinter(i);
        B=sinter(i+1);
        x=[x linspace(A,B,npts)];
        if i ~=npanfin,
            x=x(1:end-1);
        end
    end
    x=x';
else
    m = 10000;

    if a>0,
        estart = log10(a);
    else
        estart = -10;
    end
    eend = log10(b);
    texp = linspace(estart,eend,m);
    x = 10.^texp;
    if a == 0,
        x = [0 x];
    end
    x = x';
end


npts = length(x);
%
% find the function values on these interpolation points
%
rhs = fun(x);
%plot(x,rhs)
%
% (c). construct the matrix for finding the soe weights
%
A = exp(-x*xs);
%
% (d). use least squares to solve the linear system and find the weights
%
%reps = 1d-13;
%reps = 1d-8;

[ws, res] = myls(A,rhs,reps);
%
% Step 2: use Prony's method to reduce the number of nodes on [0,1]
%
% xsold=-xs';
% 
% [pole,weight,npols]=rational2(xsold,ws,1e-10);

i1=find(xs<1e-4);
xs1 = -xs(i1);
ws1 = ws(i1).';
i1=find(xs>=1e-4);
i2=find(xs<1);
n1=length(i2);
i2=intersect(i1,i2);


xs12=-xs(i2);
ws12=ws(i2).';

xs2 = -xs(n1+1:end)';
ws2 =  ws(n1+1:end);
n2 = length(xs2);
errbnd = reps/100;

%[ws1new,xs1new] = prony(xs1,ws1);

xs1 = xs1';
ws1 = ws1.';
n1old=length(xs1);
[ws1new,xs1new,bound] = squareroot(ws1,xs1,errbnd);
bound;
n1new = length(xs1new);

xs12 = xs12';
ws12 = ws12.';
n12old=length(xs12);
[ws12new,xs12new,bound] = squareroot(ws12,xs12,errbnd);
%bound
n12new = length(xs12new);
%
% Step 3: use the square root method for model reduction
%
errbnd = reps/100;
xs3 = xs2(xs2>-2e4);
n3=length(xs3);
ws3=ws2(1:n3);
xs4=xs2(n3+1:end);
ws4=ws2(n3+1:end);

%[ws2new,xs2new,bound]=squareroot(ws2,xs2,errbnd);
[ws3new,xs3new,bound]=squareroot(ws3,xs3,errbnd);
%bound
n3old=length(xs3);
n3new=length(xs3new);
[ws4new,xs4new,bound]=squareroot(ws4,xs4,errbnd);
%bound
n4old=length(xs4);
n4new=length(xs4new);

%maxerror = output(ws2,xs2,ws2new,xs2new,bound,errbnd,-8,8)

%n2new = length(xs2new)

%xs = [-xs1new; -xs2new]; ws = [ws1new; ws2new];
xs = [-xs1new;-xs12new; -xs3new; -xs4new]; ws=[ws1new;ws12new; ws3new; ws4new];
%xs = [-xs1; -xs2new]; ws = [ws1; ws2new];
%xs = [-xs1new; -xs2]; ws = [ws1new; ws2];
% xs =-pole;
% ws = weight;

nexp = length(xs);
%disp(['Total number of exponentials = ', num2str(nexp)])

%semilogx(real(xs),imag(xs),'r.')
%drawnow

%
% test the accuracy on the interval [a, b] if needed
%
if 1==1,
m = 10000;

if a>0,
    estart = log10(a);
else
    estart = -10;
end
eend = log10(b);
texp = linspace(estart,eend,m);
t = 10.^texp;
if a == 0,
    t = [0 t];
end

ftrue = fun(t);
fcomp = zeros(size(ftrue));

%figure; plot(t,ftrue,'r.');drawnow
for i = 1:length(t),
    fcomp(i) = sum(ws.*exp(-t(i)*xs));
end

fcomp = real(fcomp);
% figure;loglog(t, ftrue, 'r.', t, fcomp, 'b-')
% drawnow
%disp(['Estimated relative L2 error = ', num2str(norm(ftrue-fcomp)/norm(ftrue))])
% disp(['Estimated relative max error = ', num2str(norm(ftrue-fcomp,Inf)/norm(ftrue,Inf))])
% if min(abs(ftrue)) == 0,
%     myerr = norm(ftrue-fcomp)/norm(ftrue)
% else
%     myerr = norm(ftrue-fcomp,Inf)
% end

end

end
%
%
%
function maxerror = output(w,s,weight,pole,errorbound,errbnd,a,b)

% compute the error of the reduction on the imaginary axis on [10^a,10^b]
% sampling the interval using logrithmically equispaced points
% sampling rate is 100 points for each interval [10^i, 10^{i+1}]

nn=100;
h=1/nn;

x=a:h:b;

x=10.^x;

np=size(x,2);

error = zeros(1,np);

for i = 1:np  
    z=1i*x(i);
    f1=evaluation(w,s,z); 
    f2=evaluation(weight,pole,z);
    error(i) = abs(f1-f2);
end

maxerror=max(error);

figure(1)
loglog(x,error); hold on; xlim([10^a 10^b]);
ylim([1e-15 1e-5]);
loglog(x,errorbound*ones(1,np),'--');hold on;
loglog(x,errbnd*ones(1,np),':');hold on;
legend('the error','the theoretical bound','the input error bound');


figure(2)
plot(real(s),imag(s),'.'); grid on
title(['number of poles in the original model is ',num2str(size(s,1))]);

figure(3)
plot(real(pole),imag(pole),'rs'); grid on
title(['number of poles in reduced model is ',num2str(size(pole,1))]);

end
%
%
%
function f=evaluation(w,s,z)

% compute the rational approximation of the kernel by its pole approximation

f=(w.') * (1./(z-s));
end
%
%
%
function [sinter,sinterdiff,npanfin]=panelinit(nsub,npan)
% adaptive refinement towards both ends on [0,1], by Johan Helsing
  npanfin=npan+2*nsub;
  sinter=zeros(npanfin+1,1);
  sinter(1:npan+1)=linspace(0,1,npan+1);
  sinterdiff=ones(npan+2*nsub,1)/npan;
  for k=1:nsub
    sinter(3:end)=sinter(2:end-1);
    sinter(2)=(sinter(1)+sinter(2))/2;   
    sinterdiff(3:end)=sinterdiff(2:end-1);
    sinterdiff(2)=sinterdiff(1)/2;
    sinterdiff(1)=sinterdiff(1)/2;   
  end
  sinter(end-nsub:end)=1-flipud(sinter(1:nsub+1));
  sinterdiff(end-nsub-1:end)=flipud(sinterdiff(1:nsub+2));
end

