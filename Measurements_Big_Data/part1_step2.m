%https://www.mathworks.com/help/matlab/ref/webwrite.html

%este é o do json payload
a= 10*rand;



writeKey = 'ILB0NB5YV7O9L56G';
data = ['{"field2":', num2str(a),'}'];
url = ['https://api.thingspeak.com/update?api_key=' writeKey];
options = weboptions('RequestMethod', 'post', 'MediaType', 'application/json');

response = webwrite(url, data, options)


