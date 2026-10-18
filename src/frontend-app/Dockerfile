FROM nginx:stable-alpine
COPY src/frontend-app/nginx.conf /etc/nginx/conf.d/default.conf
COPY src/frontend-app/index.html src/frontend-app/app.js src/frontend-app/styles.css /usr/share/nginx/html/
COPY src/frontend-app/vendor/ /usr/share/nginx/html/vendor/
EXPOSE 80
